// Compares ways a Go program can answer batches of table lookups with SynBit:
// the core loaded in-process (CUDA and Vulkan Sessions that keep the table on the
// card, and one-shot Library.Run) against synbit-server over HTTP. Every answer is
// checked against Go.
//
//	go run ./cmd/corebench -core <synbit_core library> -server <synbit-server binary>
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"time"

	"synbit"
	"synbit/core"
)

func main() {
	corePath := flag.String("core", "", "core library (default $"+core.LibraryEnv+")")
	serverPath := flag.String("server", "", "synbit-server binary; empty skips the HTTP rows")
	programPath := flag.String("program", filepath.Join("core", "testdata", "gather.synbit"), "program file: out[t] = table[idx[t]]*3 + t")
	tableWords := flag.Int("table", 1<<20, "table length in words")
	calls := flag.Int("calls", 600, "timed calls per row (in groups of 20)")
	flag.Parse()

	lib, err := core.Open(*corePath)
	check(err)
	program, err := lib.LoadProgramFile(*programPath)
	check(err)
	table := make([]int32, *tableWords)
	for i := range table {
		table[i] = int32(i*7 - 1000)
	}

	type kept struct {
		backend core.Backend
		session *core.Session
		table   *core.Buffer
	}
	var sessions []kept
	for _, backend := range []core.Backend{core.CUDA, core.Vulkan} {
		session, err := lib.OpenSession(backend, 0)
		check(err)
		defer session.Close()
		dTable, err := session.Upload(core.Words(table))
		check(err)
		sessions = append(sessions, kept{backend, session, dTable})
	}

	var client *synbit.Client
	if *serverPath != "" {
		stop, url := startServer(*serverPath, program, table)
		defer stop()
		client, err = synbit.New(url, synbit.Options{})
		check(err)
		defer client.Close()
	}

	fmt.Println("| Cách gọi | Số câu mỗi lần | Trung vị (µs) | p10 (µs) | p90 (µs) |")
	fmt.Println("|---|---:|---:|---:|---:|")
	for _, n := range []int{1, 1024, 16384} {
		idx := make([]int32, n)
		want := make([]int32, n)
		for i := range idx {
			idx[i] = int32((i * 7919) % len(table))
			want[i] = table[idx[i]]*3 + int32(i)
		}
		for _, k := range sessions {
			dIdx, err := k.session.Upload(core.Words(idx))
			check(err)
			out := k.session.Output()
			row("Session "+string(k.backend)+", bảng nằm trên card", n, *calls, want, func(got []int32) error {
				if err := k.session.Write(dIdx, core.Words(idx)); err != nil {
					return err
				}
				if err := k.session.Run(program, n, nil, []*core.Buffer{k.table, dIdx}, out); err != nil {
					return err
				}
				return k.session.Download(out, core.Words(got))
			})
		}
		for _, backend := range []core.Backend{core.CUDA, core.Vulkan, core.CPU} {
			row("Run "+string(backend)+", gửi lại bảng mỗi lần", n, *calls, want, func(got []int32) error {
				return lib.Run(program, backend, 0, nil, [][]uint32{core.Words(table), core.Words(idx)}, core.Words(got))
			})
		}
		if client != nil {
			row("HTTP tới synbit-server (CUDA)", n, *calls, want, func(got []int32) error {
				answers, err := client.BatchInt32(context.Background(), idx)
				copy(got, answers)
				return err
			})
		}
	}
}

// row times groups of consecutive calls after a warm-up group and prints the
// median, p10 and p90 of the mean call time per group. Single calls are not
// timed: the Windows clock moves in steps of about 0.5 ms.
func row(name string, n, calls int, want []int32, call func([]int32) error) {
	const group = 20
	got := make([]int32, n)
	times := make([]time.Duration, 0, calls/group)
	for g := 0; g <= calls/group; g++ {
		start := time.Now()
		for i := 0; i < group; i++ {
			check(call(got))
		}
		if g > 0 {
			times = append(times, time.Since(start)/group)
		}
	}
	for i := range want {
		if got[i] != want[i] {
			panic(fmt.Sprintf("%s: answer %d is %d, want %d", name, i, got[i], want[i]))
		}
	}
	sort.Slice(times, func(a, b int) bool { return times[a] < times[b] })
	at := func(q float64) float64 { return float64(times[int(q*float64(len(times)-1))].Nanoseconds()) / 1e3 }
	fmt.Printf("| %s | %d | %.0f | %.0f | %.0f |\n", name, n, at(0.5), at(0.1), at(0.9))
}

// startServer runs synbit-server on a free local port with the program and table.
func startServer(serverPath string, program *core.Program, table []int32) (stop func(), url string) {
	dir, err := os.MkdirTemp("", "corebench")
	check(err)
	text, err := json.Marshal(program)
	check(err)
	check(os.WriteFile(filepath.Join(dir, "program.json"), text, 0o600))
	raw := make([]byte, 4*len(table))
	for i, v := range table {
		binary.LittleEndian.PutUint32(raw[4*i:], uint32(v))
	}
	check(os.WriteFile(filepath.Join(dir, "table.bin"), raw, 0o600))

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	check(err)
	address := listener.Addr().String()
	check(listener.Close())
	cmd := exec.Command(serverPath, "--program", filepath.Join(dir, "program.json"), "--table", filepath.Join(dir, "table.bin"),
		"--listen", address, "--backend", "gpu", "--max-wait-us", "0", "--pipeline-depth", "1")
	cmd.Stderr = os.Stderr
	check(cmd.Start())
	url = "http://" + address
	for deadline := time.Now().Add(60 * time.Second); ; time.Sleep(100 * time.Millisecond) {
		if response, err := http.Get(url + "/healthz"); err == nil {
			response.Body.Close()
			if response.StatusCode == http.StatusOK {
				break
			}
		}
		if time.Now().After(deadline) {
			_ = cmd.Process.Kill()
			panic("synbit-server did not become ready")
		}
	}
	return func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		_ = os.RemoveAll(dir)
	}, url
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
