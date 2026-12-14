package core

import (
	"fmt"
	"testing"
)

// The gather program over a table of 1M words, answering batches of queries:
// a CUDA or Vulkan Session keeps the table on the card, Library.Run sends it
// with every call.
// go test ./core -run - -bench . -benchtime 2s
const benchTable = 1 << 20

var benchBatches = []int{1, 1024, 16384}

func benchSetup(b *testing.B) (*Library, *Program, []int32) {
	lib := openLibrary(b)
	p := loadProgram(b, lib, "gather")
	table := make([]int32, benchTable)
	for i := range table {
		table[i] = int32(i)
	}
	return lib, p, table
}

func queries(n int) []int32 {
	idx := make([]int32, n)
	for i := range idx {
		idx[i] = int32((i * 7919) % benchTable)
	}
	return idx
}

func BenchmarkSessionGather(b *testing.B) {
	lib, p, table := benchSetup(b)
	for _, backend := range []Backend{CUDA, Vulkan} {
		s, err := lib.OpenSession(backend, 0)
		if err != nil {
			b.Fatal(err)
		}
		defer s.Close()
		dTable, err := s.Upload(Words(table))
		if err != nil {
			b.Fatal(err)
		}
		for _, mode := range []string{"run", "queue"} {
			for _, n := range benchBatches {
				b.Run(fmt.Sprintf("%s/%s/queries=%d", backend, mode, n), func(b *testing.B) {
					benchSession(b, s, p, dTable, table, n, mode == "queue")
				})
			}
		}
	}
}

// benchSession times one call = send the queries, launch, read the answers. With
// queue the launch does not wait on its own; Download waits once for it.
func benchSession(b *testing.B, s *Session, p *Program, dTable *Buffer, table []int32, n int, queue bool) {
	launch := s.Run
	if queue {
		launch = s.Queue
	}
	idx, got := queries(n), make([]int32, n)
	dIdx, err := s.Upload(Words(idx))
	if err != nil {
		b.Fatal(err)
	}
	out := s.Output()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := s.Write(dIdx, Words(idx)); err != nil {
			b.Fatal(err)
		}
		if err := launch(p, n, nil, []*Buffer{dTable, dIdx}, out); err != nil {
			b.Fatal(err)
		}
		if err := s.Download(out, Words(got)); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	if want := table[idx[n-1]]*3 + int32(n-1); got[n-1] != want {
		b.Fatalf("got %d, want %d", got[n-1], want)
	}
}

func BenchmarkRunGather(b *testing.B) {
	lib, p, table := benchSetup(b)
	for _, backend := range []Backend{CUDA, Vulkan, CPU} {
		for _, n := range benchBatches {
			b.Run(fmt.Sprintf("%s/queries=%d", backend, n), func(b *testing.B) {
				idx, got := queries(n), make([]int32, n)
				for i := 0; i < b.N; i++ {
					if err := lib.Run(p, backend, 0, nil, [][]uint32{Words(table), Words(idx)}, Words(got)); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				if want := table[idx[n-1]]*3 + int32(n-1); got[n-1] != want {
					b.Fatalf("got %d, want %d", got[n-1], want)
				}
			})
		}
	}
}
