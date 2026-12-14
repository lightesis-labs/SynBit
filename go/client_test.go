package synbit

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	return root
}

func firstExisting(paths ...string) string {
	for _, p := range paths {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

func readInt32s(t *testing.T, path string) []int32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

type fixture struct {
	command  []string
	queries  []int32
	expected []int32
	binary   string
}

// newFixture writes a lookup workload with the Python tooling and returns how to start
// the server on it; the test is skipped when the server or the Python venv is missing.
func newFixture(t *testing.T) fixture {
	t.Helper()
	root := repoRoot(t)
	exe := ""
	if runtime.GOOS == "windows" {
		exe = ".exe"
	}
	binary := firstExisting(filepath.Join(root, "server", "target", "release", "synbit-server"+exe))
	python := firstExisting(filepath.Join(root, ".venv", "Scripts", "python.exe"), filepath.Join(root, ".venv", "bin", "python"))
	if binary == "" || python == "" {
		t.Skip("synbit-server or .venv is missing")
	}
	folder := t.TempDir()
	script := "import json, sys\n" +
		"sys.path[:0] = [sys.argv[1], sys.argv[1] + '/bench']\n" +
		"import net_bench\n" +
		"print(json.dumps(net_bench.write_inputs(sys.argv[2], 'lookup', count=3000)))\n"
	out, err := exec.Command(python, "-c", script, root, folder).Output()
	if err != nil {
		t.Fatalf("writing inputs: %v", err)
	}
	var paths map[string]string
	if err := json.Unmarshal(out, &paths); err != nil {
		t.Fatal(err)
	}
	return fixture{
		binary:   binary,
		queries:  readInt32s(t, paths["queries.bin"]),
		expected: readInt32s(t, paths["expected.bin"]),
		command: []string{"--program", paths["program.json"], "--table", paths["table.bin"],
			"--listen", "127.0.0.1:0", "--backend", "cpu"},
	}
}

func (f fixture) start(t *testing.T, extra ...string) string {
	t.Helper()
	cmd := exec.Command(f.binary, append(append([]string{}, f.command...), extra...)...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })
	line, err := bufio.NewReader(stdout).ReadString('\n')
	match := regexp.MustCompile(`listening on (\S+)`).FindStringSubmatch(line)
	if err != nil || match == nil {
		t.Fatalf("server did not start: %q %v", line, err)
	}
	return "http://" + match[1]
}

func equal(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestBatchSubmitAndHealthMatchNumPy(t *testing.T) {
	f := newFixture(t)
	client, err := New(f.start(t, "--max-batch", "512"), Options{BatchMaxSize: 256})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx := context.Background()

	health, err := client.Health(ctx)
	if err != nil || health.Status != "ok" || health.Argument != "i32" {
		t.Fatalf("health %+v %v", health, err)
	}
	got, err := client.BatchInt32(ctx, f.queries[:1000])
	if err != nil || !equal(got, f.expected[:1000]) {
		t.Fatalf("batch differs: %v", err)
	}

	answers := make([]int32, 2000)
	var wg sync.WaitGroup
	var failures atomic.Int32
	for i := range answers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			answer, err := client.SubmitInt32(ctx, f.queries[i])
			if err != nil {
				failures.Add(1)
				return
			}
			answers[i] = answer
		}()
	}
	wg.Wait()
	if failures.Load() != 0 || !equal(answers, f.expected[:2000]) {
		t.Fatalf("submit answers differ (%d failures)", failures.Load())
	}
	stats, err := client.Stats(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if batches := stats["batches"].(float64); batches >= 500 { // 1 from Batch, the rest from 2000 Submit calls
		t.Fatalf("2000 submits made %v batches, expected far fewer", batches)
	}
	if batches := stats["batches"].(float64); batches > 0 {
		t.Logf("2000 submits + 1 batch -> %v server batches", batches)
	}

	if text, err := client.Query(ctx, fmt.Sprint(f.queries[0])); err != nil || text != fmt.Sprint(f.expected[0]) {
		t.Fatalf("query %q %v", text, err)
	}
	var serverErr *ServerError
	if _, err := client.Query(ctx, "abc"); !errors.As(err, &serverErr) || serverErr.Status != 400 {
		t.Fatalf("expected HTTP 400, got %v", err)
	}
	if _, err := client.Batch(ctx, nil); err == nil {
		t.Fatal("an empty batch must be refused")
	}
}

func TestOversizedBodyIsReportedAndLaterCallsWork(t *testing.T) {
	f := newFixture(t)
	client, _ := New(f.start(t, "--max-body-bytes", "400"), Options{})
	defer client.Close()
	ctx := context.Background()
	var serverErr *ServerError
	if _, err := client.BatchInt32(ctx, f.queries[:200]); !errors.As(err, &serverErr) || serverErr.Status != 413 {
		t.Fatalf("expected HTTP 413, got %v", err)
	}
	got, err := client.BatchInt32(ctx, f.queries[:50])
	if err != nil || !equal(got, f.expected[:50]) {
		t.Fatalf("after the refusal: %v", err)
	}
}

func TestBatchMaxWaitCollectsLateArrivals(t *testing.T) {
	var sizes []int
	var mu sync.Mutex
	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		sizes = append(sizes, len(body)/4)
		mu.Unlock()
		_, _ = w.Write(body)
	}))
	defer stub.Close()
	client, _ := New(stub.URL, Options{BatchMaxWait: 100 * time.Millisecond})
	defer client.Close()
	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			time.Sleep(time.Duration(i) * 2 * time.Millisecond)
			if _, err := client.Submit(context.Background(), uint32(i)); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	mu.Lock()
	defer mu.Unlock()
	if len(sizes) != 1 || sizes[0] != 10 {
		t.Fatalf("expected one batch of 10, got %v", sizes)
	}
}

func TestServerErrorFailsEveryWaitingCaller(t *testing.T) {
	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		http.Error(w, "worker stopped", http.StatusServiceUnavailable)
	}))
	defer stub.Close()
	client, _ := New(stub.URL, Options{})
	defer client.Close()
	var wg sync.WaitGroup
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var serverErr *ServerError
			if _, err := client.Submit(context.Background(), uint32(i)); !errors.As(err, &serverErr) || serverErr.Status != 503 {
				t.Errorf("caller %d got %v", i, err)
			}
		}()
	}
	wg.Wait()
}

func TestSubmitHonoursContextAndClose(t *testing.T) {
	release := make(chan struct{})
	stub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		<-release
		_, _ = w.Write(body)
	}))
	defer stub.Close()
	client, _ := New(stub.URL, Options{})
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := client.Submit(ctx, 1); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected a deadline error, got %v", err)
	}
	close(release)
	client.Close()
	client.Close() // closing twice is harmless
	if _, err := client.Submit(context.Background(), 1); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if _, err := client.Batch(context.Background(), []uint32{1}); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
}

func TestConnectionTheServerClosedIsReplayed(t *testing.T) {
	stub := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_, _ = w.Write(body)
	}))
	stub.Config.SetKeepAlivesEnabled(true)
	stub.Start()
	defer stub.Close()
	client, _ := New(stub.URL, Options{MaxConns: 1})
	defer client.Close()
	for round := uint32(0); round < 5; round++ {
		got, err := client.Batch(context.Background(), []uint32{round, round + 1})
		if err != nil || got[0] != round || got[1] != round+1 {
			t.Fatalf("round %d: %v %v", round, got, err)
		}
		stub.CloseClientConnections() // the idle connection is gone before the next call
	}
}

func TestNewRejectsWhatIsNotAnHTTPURL(t *testing.T) {
	for _, bad := range []string{"https://127.0.0.1:1", "127.0.0.1:8080", "", "ftp://x"} {
		if _, err := New(bad, Options{}); err == nil {
			t.Errorf("%q should be refused", bad)
		}
	}
}
