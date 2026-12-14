// Package core runs SynBit programs inside the Go process by calling the Rust
// core library (synbit_core.dll, libsynbit_core.so) directly: no server, no
// network, no Python. Arrays are passed as pointers and read or written in place;
// only the program and the scalars cross as a short JSON text.
//
// Two ways to run:
//
//   - Library.Run: one launch on "cpu", "gpu" (CUDA), "vulkan" or "auto". For the
//     card backends the arrays are copied to the card and back on every call.
//   - Session: a CUDA or Vulkan context that keeps arrays and compiled kernels on
//     the card between calls, so a large table is uploaded once and each call
//     moves only the new inputs and the answers.
//
// Every array is a []uint32 of 32-bit words; which type they hold (i32, u32 or
// f32) is fixed by the program. Words converts []int32 and []float32 without
// copying; I32 and F32 encode scalar arguments.
package core

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"unsafe"
)

// LibraryEnv names the environment variable Open reads when given no path.
const LibraryEnv = "SYNBIT_CORE_LIBRARY"

// Backend selects where Library.Run executes.
type Backend string

const (
	CPU    Backend = "cpu"
	CUDA   Backend = "gpu"
	Vulkan Backend = "vulkan"
	// Auto (Library.Run only) runs on the processor or the card, whichever has
	// been measured quicker for that program at that size.
	Auto Backend = "auto"
)

// Error is a failure reported by the Rust core: a fault while running (index out
// of bounds, loop budget exhausted), a damaged program file, a device error.
type Error struct{ Message string }

func (e *Error) Error() string { return "synbit core: " + e.Message }

// Library is the loaded Rust core. It is safe for concurrent use and stays
// loaded for the life of the process.
type Library struct {
	native *native
}

// Open loads the core library at path, or at $SYNBIT_CORE_LIBRARY when path is "".
func Open(path string) (*Library, error) {
	if path == "" {
		path = os.Getenv(LibraryEnv)
	}
	if path == "" {
		return nil, fmt.Errorf("synbit core: no library path given and %s is not set", LibraryEnv)
	}
	n, err := loadNative(path)
	if err != nil {
		return nil, err
	}
	return &Library{native: n}, nil
}

// Program is a checked SynBit program. Scalars, Arrays and Returns list its
// argument and result types ("i32", "u32", "f32"; Returns may be "none").
type Program struct {
	Scalars     []string `json:"scalars"`
	Arrays      []string `json:"arrays"`
	Returns     string   `json:"returns"`
	ScalarNames []string `json:"scalar_names,omitempty"`
	ArrayNames  []string `json:"array_names,omitempty"`
	raw         json.RawMessage
}

// MarshalJSON returns the program exactly as the core decoded it.
func (p *Program) MarshalJSON() ([]byte, error) { return p.raw, nil }

// LoadProgram decodes and checks the bytes of a program file. A damaged file
// (wrong checksum, unknown version, code that fails the checks) is an error.
func (l *Library) LoadProgram(data []byte) (*Program, error) {
	// serde reads bytes as a JSON array of numbers; encoding/json would write base64.
	numbers := make([]uint16, len(data))
	for i, b := range data {
		numbers[i] = uint16(b)
	}
	var raw json.RawMessage
	if err := l.request(map[string]any{"op": "decode", "data": numbers}, &raw); err != nil {
		return nil, err
	}
	p := &Program{raw: raw}
	if err := json.Unmarshal(raw, p); err != nil {
		return nil, fmt.Errorf("synbit core: decoded program: %w", err)
	}
	return p, nil
}

// LoadProgramFile reads and decodes a program file.
func (l *Library) LoadProgramFile(path string) (*Program, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return l.LoadProgram(data)
}

// Run executes one thread per word of out. arrays follow the program's array
// arguments and are updated in place where the program writes them; out receives
// each thread's return value (its content is unspecified for programs that return
// nothing). No two slices may share memory.
func (l *Library) Run(p *Program, backend Backend, device int, scalars []uint32, arrays [][]uint32, out []uint32) error {
	if err := checkDisjoint(append([][]uint32{out}, arrays...)); err != nil {
		return err
	}
	input, err := json.Marshal(map[string]any{
		"backend": backend,
		"program": p,
		"scalars": nonNil(scalars),
		"device":  device,
	})
	if err != nil {
		return err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pointers := make([]unsafe.Pointer, len(arrays)+1)
	lens := make([]uintptr, len(arrays)+1)
	for i, a := range arrays {
		pointers[i] = pinned(&pin, a)
		lens[i] = uintptr(len(a))
	}
	// The core reads the pointer and length tables, so they are pinned too; the
	// extra last element keeps them non-empty when the program takes no arrays.
	pin.Pin(&pointers[0])
	pin.Pin(&lens[0])
	reply, err := l.native.run(cText(input), unsafe.Pointer(&pointers[0]), unsafe.Pointer(&lens[0]),
		uintptr(len(arrays)), pinned(&pin, out), uintptr(len(out)))
	if err != nil {
		return err
	}
	return decodeReply(reply, nil)
}

// Word is a 32-bit element type that SynBit arrays hold.
type Word interface{ ~int32 | ~uint32 | ~float32 }

// Words views s as raw 32-bit words without copying; writes through either slice
// are seen by the other.
func Words[T Word](s []T) []uint32 {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*uint32)(unsafe.Pointer(&s[0])), len(s))
}

// F32 encodes a float32 scalar argument.
func F32(v float32) uint32 { return math.Float32bits(v) }

// I32 encodes an int32 scalar argument.
func I32(v int32) uint32 { return uint32(v) }

// request sends one JSON operation to synbit_request and decodes "ok" into result.
func (l *Library) request(op map[string]any, result any) error {
	input, err := json.Marshal(op)
	if err != nil {
		return err
	}
	reply, err := l.native.request(cText(input))
	if err != nil {
		return err
	}
	return decodeReply(reply, result)
}

// decodeReply reads the core's {"ok": ...} or {"error": "..."} answer.
func decodeReply(reply string, result any) error {
	var r struct {
		Ok    json.RawMessage `json:"ok"`
		Error *string         `json:"error"`
	}
	if err := json.Unmarshal([]byte(reply), &r); err != nil {
		return fmt.Errorf("synbit core: unreadable reply %q: %w", reply, err)
	}
	if r.Error != nil {
		return &Error{Message: *r.Error}
	}
	if r.Ok == nil {
		return fmt.Errorf("synbit core: reply has neither ok nor error: %q", reply)
	}
	if result == nil {
		return nil
	}
	return json.Unmarshal(r.Ok, result)
}

// cText returns a NUL-terminated copy of s for the C side.
func cText(s []byte) *byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return &b[0]
}

// goString copies a NUL-terminated string owned by the core.
func goString(p unsafe.Pointer) string {
	n := 0
	for *(*byte)(unsafe.Add(p, n)) != 0 {
		n++
	}
	return string(unsafe.Slice((*byte)(p), n))
}

// pinned pins the first word of a and returns its address (nil when a is empty).
func pinned(pin *runtime.Pinner, a []uint32) unsafe.Pointer {
	if len(a) == 0 {
		return nil
	}
	pin.Pin(&a[0])
	return unsafe.Pointer(&a[0])
}

// checkDisjoint rejects slices that share memory: the core writes them in place.
func checkDisjoint(slices [][]uint32) error {
	for i, a := range slices {
		for _, b := range slices[i+1:] {
			if len(a) == 0 || len(b) == 0 {
				continue
			}
			aStart, bStart := uintptr(unsafe.Pointer(&a[0])), uintptr(unsafe.Pointer(&b[0]))
			if aStart < bStart+uintptr(len(b))*4 && bStart < aStart+uintptr(len(a))*4 {
				return errors.New("synbit core: two array arguments share memory")
			}
		}
	}
	return nil
}

// nonNil makes an empty scalar list encode as [] rather than null.
func nonNil(s []uint32) []uint32 {
	if s == nil {
		return []uint32{}
	}
	return s
}
