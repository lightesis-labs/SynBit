package core

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
)

// Buffer is an array kept on the card by a Session.
type Buffer struct {
	owner *Session
	id    uint64
	words int
}

// Words is the buffer's length in 32-bit words.
func (b *Buffer) Words() int { return b.words }

// Session is a CUDA or Vulkan context on one device that keeps arrays and
// compiled kernels on the card between calls. It is safe for concurrent use;
// calls on one session run one at a time.
type Session struct {
	lib    *Library
	cuda   bool
	ctx    uint64
	mu     sync.Mutex
	nextID uint64
	keys   map[*Program]*kernelKey
	closed bool
}

// kernelKey names one program's kernel in the core.
type kernelKey struct {
	id uint64
	// built is set once a launch succeeded, so the text need not be sent again.
	built bool
}

// OpenSession opens a context on device (0 is the first card) of backend CUDA
// or Vulkan. Both behave the same.
func (l *Library) OpenSession(backend Backend, device int) (*Session, error) {
	if backend != CUDA && backend != Vulkan {
		return nil, fmt.Errorf("synbit core: a session needs %q or %q, not %q", CUDA, Vulkan, backend)
	}
	var opened struct {
		Ctx uint64 `json:"ctx"`
	}
	cuda := backend == CUDA
	if err := l.resident(cuda, map[string]any{"op": "open", "device": device}, nil, &opened); err != nil {
		return nil, err
	}
	return &Session{lib: l, cuda: cuda, ctx: opened.Ctx, keys: map[*Program]*kernelKey{}}, nil
}

// Upload copies data to a new array on the card.
func (s *Session) Upload(data []uint32) (*Buffer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return nil, err
	}
	b := &Buffer{owner: s, id: s.newID()}
	if err := s.write(b, data); err != nil {
		return nil, err
	}
	return b, nil
}

// Write replaces the content of b with data; the length may change.
func (s *Session) Write(b *Buffer, data []uint32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return err
	}
	if err := s.owns(b); err != nil {
		return err
	}
	return s.write(b, data)
}

// Output reserves an array that Run fills with one return value per thread.
func (s *Session) Output() *Buffer {
	s.mu.Lock()
	defer s.mu.Unlock()
	return &Buffer{owner: s, id: s.newID()}
}

// Run launches n threads of p over arrays already on the card and waits. Their
// return values go to out, which must not also be an argument. A fault is
// returned here and leaves out empty.
func (s *Session) Run(p *Program, n int, scalars []uint32, arrays []*Buffer, out *Buffer) error {
	return s.launch(p, n, scalars, arrays, out, false)
}

// Queue records a launch like Run without waiting, so several launches go to the
// card together. Download, Write and Flush wait for them; a fault in any of them
// is reported by that next call.
func (s *Session) Queue(p *Program, n int, scalars []uint32, arrays []*Buffer, out *Buffer) error {
	return s.launch(p, n, scalars, arrays, out, true)
}

// Flush waits for queued launches and reports the first fault among them.
func (s *Session) Flush() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return err
	}
	return s.call(map[string]any{"op": "flush"}, nil)
}

// Download copies b from the card into into, which must hold exactly b.Words().
func (s *Session) Download(b *Buffer, into []uint32) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return err
	}
	if err := s.owns(b); err != nil {
		return err
	}
	if len(into) != b.words {
		return fmt.Errorf("synbit core: download into %d words, buffer has %d", len(into), b.words)
	}
	if b.words == 0 {
		// Nothing to copy; faults of queued launches are still reported.
		return s.call(map[string]any{"op": "flush"}, nil)
	}
	return s.call(map[string]any{"op": "download", "id": b.id}, into)
}

// Free releases b on the card.
func (s *Session) Free(b *Buffer) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return err
	}
	if err := s.owns(b); err != nil {
		return err
	}
	if err := s.call(map[string]any{"op": "free", "id": b.id}, nil); err != nil {
		return err
	}
	b.words = 0
	return nil
}

// Close releases the context with all its arrays and kernels. Later calls fail.
func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	return s.call(map[string]any{"op": "close"}, nil)
}

func (s *Session) launch(p *Program, n int, scalars []uint32, arrays []*Buffer, out *Buffer, queue bool) error {
	if n < 0 || n > math.MaxUint32 {
		return fmt.Errorf("synbit core: thread count %d out of range", n)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return err
	}
	ids := make([]uint64, len(arrays))
	for i, a := range arrays {
		if err := s.owns(a); err != nil {
			return err
		}
		ids[i] = a.id
	}
	if err := s.owns(out); err != nil {
		return err
	}
	if slices.Contains(ids, out.id) {
		return errors.New("synbit core: output buffer is also an argument")
	}
	key := s.keys[p]
	if key == nil {
		key = &kernelKey{id: uint64(len(s.keys) + 1)}
		s.keys[p] = key
	}
	op := map[string]any{
		"op": "run", "n": n, "scalars": nonNil(scalars), "arrays": ids, "out": out.id, "defer": queue,
	}
	if !key.built {
		// The program text goes to the core once; later launches name it by key.
		op["program"] = p
	}
	op["key"] = key.id
	if err := s.call(op, nil); err != nil {
		out.words = 0
		return err
	}
	out.words = n
	// With no threads nothing was launched: the core has not built the kernel and
	// keeps no output, so the empty array is stored here.
	if n == 0 {
		return s.write(out, nil)
	}
	key.built = true
	return nil
}

func (s *Session) write(b *Buffer, data []uint32) error {
	if err := s.call(map[string]any{"op": "upload", "id": b.id}, data); err != nil {
		return err
	}
	b.words = len(data)
	return nil
}

func (s *Session) newID() uint64 {
	s.nextID++
	return s.nextID
}

func (s *Session) usable() error {
	if s.closed {
		return errors.New("synbit core: session is closed")
	}
	return nil
}

// owns rejects a buffer of another session: its number would name a different
// array on this one.
func (s *Session) owns(b *Buffer) error {
	if b == nil || b.owner != s {
		return errors.New("synbit core: buffer does not belong to this session")
	}
	return nil
}

// call sends one operation on this session's context.
func (s *Session) call(op map[string]any, data []uint32) error {
	op["ctx"] = s.ctx
	return s.lib.resident(s.cuda, op, data, nil)
}

// resident sends one operation to synbit_cuda_resident or
// synbit_vulkan_resident; data is read by upload and written by download.
func (l *Library) resident(cuda bool, op map[string]any, data []uint32, result any) error {
	input, err := json.Marshal(op)
	if err != nil {
		return err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	reply, err := l.native.resident(cuda, cText(input), pinned(&pin, data), uintptr(len(data)))
	if err != nil {
		return err
	}
	return decodeReply(reply, result)
}
