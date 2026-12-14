//go:build windows

package core

import (
	"errors"
	"fmt"
	"syscall"
	"unsafe"
)

// native holds the entry points of the loaded core. Windows loads the DLL with
// the standard library, so no C compiler (cgo) is needed.
type native struct {
	requestFn, runFn, vulkanFn, cudaFn, freeFn uintptr
}

func loadNative(path string) (*native, error) {
	dll, err := syscall.LoadDLL(path)
	if err != nil {
		return nil, fmt.Errorf("synbit core: load %s: %w", path, err)
	}
	find := func(name string) (uintptr, error) {
		proc, err := dll.FindProc(name)
		if err != nil {
			return 0, fmt.Errorf("synbit core: %s: %w", path, err)
		}
		return proc.Addr(), nil
	}
	n := &native{}
	for name, target := range map[string]*uintptr{
		"synbit_request": &n.requestFn, "synbit_run": &n.runFn,
		"synbit_vulkan_resident": &n.vulkanFn, "synbit_cuda_resident": &n.cudaFn,
		"synbit_free": &n.freeFn,
	} {
		if *target, err = find(name); err != nil {
			return nil, err
		}
	}
	return n, nil
}

func (n *native) request(input *byte) (string, error) {
	r, _, _ := syscall.SyscallN(n.requestFn, uintptr(unsafe.Pointer(input)))
	return n.take(r)
}

func (n *native) run(input *byte, buffers, lens unsafe.Pointer, count uintptr, out unsafe.Pointer, threads uintptr) (string, error) {
	r, _, _ := syscall.SyscallN(n.runFn, uintptr(unsafe.Pointer(input)), uintptr(buffers), uintptr(lens),
		count, uintptr(out), threads)
	return n.take(r)
}

func (n *native) resident(cuda bool, input *byte, data unsafe.Pointer, words uintptr) (string, error) {
	entry := n.vulkanFn
	if cuda {
		entry = n.cudaFn
	}
	r, _, _ := syscall.SyscallN(entry, uintptr(unsafe.Pointer(input)), uintptr(data), words)
	return n.take(r)
}

// take copies a reply string returned by the core and frees it.
func (n *native) take(r uintptr) (string, error) {
	if r == 0 {
		return "", errors.New("synbit core: null reply")
	}
	// r is memory owned by the core, not the Go heap.
	s := goString(*(*unsafe.Pointer)(unsafe.Pointer(&r)))
	syscall.SyscallN(n.freeFn, r)
	return s, nil
}
