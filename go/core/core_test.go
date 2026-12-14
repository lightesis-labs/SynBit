package core

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
)

// backends lists where tests run: all three, or $SYNBIT_TEST_BACKENDS (comma
// separated) on machines without some of them, such as a container with no card.
var backends = func() []Backend {
	names := os.Getenv("SYNBIT_TEST_BACKENDS")
	if names == "" {
		return []Backend{CPU, CUDA, Vulkan}
	}
	var list []Backend
	for _, name := range strings.Split(names, ",") {
		list = append(list, Backend(strings.TrimSpace(name)))
	}
	return list
}()

// openLibrary loads the core from $SYNBIT_CORE_LIBRARY or the repository's release build.
func openLibrary(t testing.TB) *Library {
	t.Helper()
	path := os.Getenv(LibraryEnv)
	if path == "" {
		name := map[string]string{"windows": "synbit_core.dll", "darwin": "libsynbit_core.dylib"}[runtime.GOOS]
		if name == "" {
			name = "libsynbit_core.so"
		}
		path = filepath.Join("..", "..", "rust", "target", "release", name)
		if _, err := os.Stat(path); err != nil {
			t.Skipf("core library not built (%v); build rust/ or set %s", err, LibraryEnv)
		}
	}
	lib, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	return lib
}

func loadProgram(t testing.TB, lib *Library, name string) *Program {
	t.Helper()
	p, err := lib.LoadProgramFile(filepath.Join("testdata", name+".synbit"))
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestScaleOffsetMatchesGoOnEveryBackend(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "scale_offset")
	if got := []string{p.Arrays[0], p.Scalars[0], p.Returns}; got[0] != "f32" || got[1] != "f32" || got[2] != "f32" {
		t.Fatalf("program types %v", got)
	}
	a := make([]float32, 10000)
	for i := range a {
		a[i] = float32(i)*0.37 - 1234.5
	}
	scale, offset := float32(1.5), float32(-3.25)
	for _, backend := range backends {
		out := make([]float32, len(a))
		if err := lib.Run(p, backend, 0, []uint32{F32(scale), F32(offset)}, [][]uint32{Words(a)}, Words(out)); err != nil {
			t.Fatalf("%s: %v", backend, err)
		}
		for i, x := range a {
			// The conversion rounds the product, so Go cannot fuse it into the add.
			want := float32(x*scale) + offset
			if math.Float32bits(out[i]) != math.Float32bits(want) {
				t.Fatalf("%s: out[%d] = %v, want %v", backend, i, out[i], want)
			}
		}
	}
}

func TestGatherFaultsOutOfBounds(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "gather")
	a := []int32{10, 20, 30, 40}
	for _, backend := range backends {
		out := make([]int32, 3)
		if err := lib.Run(p, backend, 0, nil, [][]uint32{Words(a), Words([]int32{3, 0, 2})}, Words(out)); err != nil {
			t.Fatalf("%s: %v", backend, err)
		}
		if want := []int32{120, 31, 92}; out[0] != want[0] || out[1] != want[1] || out[2] != want[2] {
			t.Fatalf("%s: got %v, want %v", backend, out, want)
		}
		err := lib.Run(p, backend, 0, nil, [][]uint32{Words(a), Words([]int32{0, 4, 1})}, Words(out))
		var coreErr *Error
		if !errors.As(err, &coreErr) {
			t.Fatalf("%s: index 4 of 4 words: got %v, want a core fault", backend, err)
		}
	}
}

func TestProgramWritesArrayInPlace(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "double_into")
	for _, backend := range backends {
		a := []int32{1, -2, 3, math.MaxInt32}
		b := make([]int32, len(a))
		if err := lib.Run(p, backend, 0, nil, [][]uint32{Words(a), Words(b)}, make([]uint32, len(a))); err != nil {
			t.Fatalf("%s: %v", backend, err)
		}
		for i := range a {
			if b[i] != a[i]*2 { // int32 wraps like the kernel
				t.Fatalf("%s: b = %v", backend, b)
			}
		}
	}
}

func TestDamagedProgramIsRejected(t *testing.T) {
	lib := openLibrary(t)
	data, err := os.ReadFile(filepath.Join("testdata", "gather.synbit"))
	if err != nil {
		t.Fatal(err)
	}
	for i := range data {
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x10
		if _, err := lib.LoadProgram(bad); err == nil {
			t.Fatalf("byte %d flipped: program accepted", i)
		}
	}
	if _, err := lib.LoadProgram(data[:len(data)-4]); err == nil {
		t.Fatal("truncated program accepted")
	}
}

func TestSharedArgumentMemoryIsRejected(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "double_into")
	a := make([]uint32, 8)
	if err := lib.Run(p, CPU, 0, nil, [][]uint32{a[:4], a[2:6]}, make([]uint32, 4)); err == nil {
		t.Fatal("overlapping arrays accepted")
	}
}

func TestConcurrentRuns(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "gather")
	a := []int32{5, 6, 7}
	var wg sync.WaitGroup
	errs := make(chan error, 32)
	for g := 0; g < 32; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			backend := backends[g%len(backends)]
			out := make([]int32, 3)
			if err := lib.Run(p, backend, 0, nil, [][]uint32{Words(a), Words([]int32{2, 1, 0})}, Words(out)); err != nil {
				errs <- err
				return
			}
			if out[0] != 21 || out[1] != 19 || out[2] != 17 {
				errs <- errors.New("wrong answer " + string(backend))
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

// onSessions runs test with one session per card backend listed in backends.
func onSessions(t *testing.T, test func(t *testing.T, lib *Library, s *Session)) {
	for _, backend := range []Backend{CUDA, Vulkan} {
		t.Run(string(backend), func(t *testing.T) {
			if !slices.Contains(backends, backend) {
				t.Skipf("%s not in SYNBIT_TEST_BACKENDS", backend)
			}
			lib := openLibrary(t)
			s, err := lib.OpenSession(backend, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			test(t, lib, s)
		})
	}
}

func TestSessionKeepsTableOnCard(t *testing.T) { onSessions(t, sessionKeepsTableOnCard) }

func sessionKeepsTableOnCard(t *testing.T, lib *Library, s *Session) {
	p := loadProgram(t, lib, "gather")

	table := make([]int32, 1<<16)
	for i := range table {
		table[i] = int32(i*7 - 1000)
	}
	dTable, err := s.Upload(Words(table)) // once
	if err != nil {
		t.Fatal(err)
	}
	dIdx, err := s.Upload(Words([]int32{0, 0}))
	if err != nil {
		t.Fatal(err)
	}
	out := s.Output()
	for round, idx := range [][]int32{{1, 2, 3}, {65535, 0}, {42}} {
		if err := s.Write(dIdx, Words(idx)); err != nil {
			t.Fatal(err)
		}
		if err := s.Run(p, len(idx), nil, []*Buffer{dTable, dIdx}, out); err != nil {
			t.Fatal(err)
		}
		got := make([]int32, out.Words())
		if err := s.Download(out, Words(got)); err != nil {
			t.Fatal(err)
		}
		for i, j := range idx {
			if want := table[j]*3 + int32(i); got[i] != want {
				t.Fatalf("round %d: got[%d] = %d, want %d", round, i, got[i], want)
			}
		}
	}

	// A fault leaves no output, and the session keeps working afterwards.
	if err := s.Write(dIdx, Words([]int32{1 << 16})); err != nil {
		t.Fatal(err)
	}
	var coreErr *Error
	if err := s.Run(p, 1, nil, []*Buffer{dTable, dIdx}, out); !errors.As(err, &coreErr) || out.Words() != 0 {
		t.Fatalf("out-of-bounds run: err %v, output %d words", err, out.Words())
	}
	if err := s.Write(dIdx, Words([]int32{5})); err != nil {
		t.Fatal(err)
	}
	if err := s.Run(p, 1, nil, []*Buffer{dTable, dIdx}, out); err != nil {
		t.Fatalf("after fault: %v", err)
	}
}

func TestSessionQueueAndFlush(t *testing.T) { onSessions(t, sessionQueueAndFlush) }

func sessionQueueAndFlush(t *testing.T, lib *Library, s *Session) {
	double := loadProgram(t, lib, "double_into")
	gather := loadProgram(t, lib, "gather")
	a := []int32{1, 2, 3, 4}
	dA, err := s.Upload(Words(a))
	if err != nil {
		t.Fatal(err)
	}
	dB, err := s.Upload(make([]uint32, len(a)))
	if err != nil {
		t.Fatal(err)
	}
	unused := s.Output()
	// Two launches sent together: B = 2A, then a gather from B with indices A =
	// {1,2,3,4}, whose last index is out of bounds. Flush reports that fault.
	if err := s.Queue(double, len(a), nil, []*Buffer{dA, dB}, unused); err != nil {
		t.Fatal(err)
	}
	if err := s.Queue(gather, len(a), nil, []*Buffer{dB, dA}, s.Output()); err != nil {
		t.Fatal(err)
	}
	var coreErr *Error
	if err := s.Flush(); !errors.As(err, &coreErr) {
		t.Fatalf("queued fault: Flush returned %v", err)
	}
	b := make([]int32, len(a))
	if err := s.Download(dB, Words(b)); err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if b[i] != a[i]*2 {
			t.Fatalf("b = %v", b)
		}
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if err := s.Flush(); err == nil {
		t.Fatal("closed session still usable")
	}
}

func TestSessionEmptyRunAndMisuse(t *testing.T) { onSessions(t, sessionEmptyRunAndMisuse) }

func sessionEmptyRunAndMisuse(t *testing.T, lib *Library, s *Session) {
	p := loadProgram(t, lib, "gather")
	table, err := s.Upload(Words([]int32{10, 20, 30}))
	if err != nil {
		t.Fatal(err)
	}
	idx, err := s.Upload(Words([]int32{2}))
	if err != nil {
		t.Fatal(err)
	}
	out := s.Output()
	// A first launch of no threads builds nothing; the next one must still work.
	if err := s.Run(p, 0, nil, []*Buffer{table, idx}, out); err != nil {
		t.Fatal(err)
	}
	if err := s.Run(p, 1, nil, []*Buffer{table, idx}, out); err != nil {
		t.Fatalf("after an empty run: %v", err)
	}
	if err := s.Run(p, 1, nil, []*Buffer{table, idx}, idx); err == nil || idx.Words() != 1 {
		t.Fatalf("output as argument: err %v, argument has %d words", err, idx.Words())
	}
	got := make([]int32, 1)
	if err := s.Download(out, Words(got)); err != nil || got[0] != 90 {
		t.Fatalf("got %v, err %v", got, err)
	}
}

// Buffer numbers repeat between sessions, so a foreign one would silently name
// another array.
func TestSessionRefusesForeignBuffers(t *testing.T) { onSessions(t, sessionForeignBuffers) }

func sessionForeignBuffers(t *testing.T, lib *Library, s *Session) {
	other, err := lib.OpenSession(CUDA, 0)
	if !s.cuda {
		other, err = lib.OpenSession(Vulkan, 0)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	p := loadProgram(t, lib, "gather")
	table, err := s.Upload(Words([]int32{10, 20, 30}))
	if err != nil {
		t.Fatal(err)
	}
	foreign, err := other.Upload(Words([]int32{1}))
	if err != nil {
		t.Fatal(err)
	}
	out := s.Output()
	for name, err := range map[string]error{
		"argument": s.Run(p, 1, nil, []*Buffer{table, foreign}, out),
		"output":   s.Run(p, 1, nil, []*Buffer{table, table}, foreign),
		"nil":      s.Run(p, 1, nil, []*Buffer{table, nil}, out),
		"write":    s.Write(foreign, Words([]int32{2})),
		"download": s.Download(foreign, make([]uint32, 1)),
		"free":     s.Free(foreign),
	} {
		if err == nil || !strings.Contains(err.Error(), "does not belong") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestSessionNeedsACard(t *testing.T) {
	lib := openLibrary(t)
	if _, err := lib.OpenSession(CPU, 0); err == nil {
		t.Fatal("opened a session on the CPU")
	}
}

// Auto picks a side from measured times; the answer must not depend on it.
func TestAutoBackendMatchesCPU(t *testing.T) {
	lib := openLibrary(t)
	p := loadProgram(t, lib, "scale_offset")
	a := make([]float32, 70000)
	for i := range a {
		a[i] = float32(i)*0.37 - 1234.5
	}
	scalars := []uint32{F32(float32(1.5)), F32(float32(-3.25))}
	want := make([]uint32, len(a))
	if err := lib.Run(p, CPU, 0, scalars, [][]uint32{Words(a)}, want); err != nil {
		t.Fatal(err)
	}
	for call := range 6 {
		got := make([]uint32, len(a))
		if err := lib.Run(p, Auto, 0, scalars, [][]uint32{Words(a)}, got); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("call %d differs from the CPU", call)
		}
	}
}
