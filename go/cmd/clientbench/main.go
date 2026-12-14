// Same modes as bench/client_bench.py, from Go.
//
//	go run ./cmd/clientbench <http://host:port> <queries.bin> <expected.bin> [repeat]
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"synbit"
)

func readInt32s(path string) []int32 {
	raw, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// workers runs call(value) for the first count queries from `concurrency` goroutines.
func workers(count, concurrency int, queries []int32, call func(int32) (int32, error)) []int32 {
	answers := make([]int32, count)
	var cursor atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(cursor.Add(1)) - 1
				if i >= count {
					return
				}
				answer, err := call(queries[i])
				if err != nil {
					panic(err)
				}
				answers[i] = answer
			}
		}()
	}
	wg.Wait()
	return answers
}

func main() {
	if len(os.Args) < 4 {
		fmt.Fprintln(os.Stderr, "usage: clientbench <url> <queries.bin> <expected.bin> [repeat]")
		os.Exit(2)
	}
	url, queries, expected := os.Args[1], readInt32s(os.Args[2]), readInt32s(os.Args[3])
	repeat := 3
	if len(os.Args) > 4 {
		repeat, _ = strconv.Atoi(os.Args[4])
	}
	ctx := context.Background()
	getValues := min(20000, len(queries))

	type mode struct {
		name  string
		count int
		run   func(c *synbit.Client) []int32
	}
	modes := []mode{
		{"one GET per value (64 conns)", getValues, func(c *synbit.Client) []int32 {
			return workers(getValues, 64, queries, func(q int32) (int32, error) {
				text, err := c.Query(ctx, strconv.Itoa(int(q)))
				n, _ := strconv.Atoi(text)
				return int32(n), err
			})
		}},
		{"Submit, 1024 goroutines", len(queries), func(c *synbit.Client) []int32 {
			return workers(len(queries), 1024, queries, func(q int32) (int32, error) { return c.SubmitInt32(ctx, q) })
		}},
		{"BatchInt32, chunks of 65536", len(queries), func(c *synbit.Client) []int32 {
			out := make([]int32, 0, len(queries))
			for at := 0; at < len(queries); at += 65536 {
				part, err := c.BatchInt32(ctx, queries[at:min(at+65536, len(queries))])
				if err != nil {
					panic(err)
				}
				out = append(out, part...)
			}
			return out
		}},
	}
	for _, m := range modes {
		var times []float64
		for r := 0; r < repeat; r++ {
			client, err := synbit.New(url, synbit.Options{BatchMaxSize: 4096})
			if err != nil {
				panic(err)
			}
			started := time.Now()
			answers := m.run(client)
			times = append(times, time.Since(started).Seconds())
			client.Close()
			for i := 0; i < m.count; i++ {
				if answers[i] != expected[i] {
					panic(fmt.Sprintf("%s: wrong answer at %d", m.name, i))
				}
			}
		}
		sort.Float64s(times)
		seconds := times[len(times)/2]
		line, _ := json.Marshal(map[string]any{"mode": "go " + m.name, "values": m.count, "seconds": seconds, "values_per_s": float64(m.count) / seconds})
		fmt.Println(string(line))
	}
}
