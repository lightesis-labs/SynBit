//go:build !windows && cgo

package core

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef char *(*request_fn)(const char *);
typedef char *(*run_fn)(const char *, uint32_t *const *, const size_t *, size_t, uint32_t *, size_t);
typedef char *(*resident_fn)(const char *, uint32_t *, size_t);
typedef void (*free_fn)(char *);

static char *call_request(void *f, const char *in) { return ((request_fn)f)(in); }
static char *call_run(void *f, const char *in, void *buffers, void *lens, size_t count, void *out, size_t n) {
	return ((run_fn)f)(in, (uint32_t *const *)buffers, (const size_t *)lens, count, (uint32_t *)out, n);
}
static char *call_resident(void *f, const char *in, void *data, size_t len) {
	return ((resident_fn)f)(in, (uint32_t *)data, len);
}
static void call_free(void *f, char *s) { ((free_fn)f)(s); }
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

// native holds the entry points of the loaded core, opened with dlopen.
type native struct {
	requestFn, runFn, vulkanFn, cudaFn, freeFn unsafe.Pointer
}

func loadNative(path string) (*native, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	handle := C.dlopen(cpath, C.RTLD_NOW|C.RTLD_LOCAL)
	if handle == nil {
		return nil, fmt.Errorf("synbit core: load %s: %s", path, C.GoString(C.dlerror()))
	}
	n := &native{}
	for name, target := range map[string]*unsafe.Pointer{
		"synbit_request": &n.requestFn, "synbit_run": &n.runFn,
		"synbit_vulkan_resident": &n.vulkanFn, "synbit_cuda_resident": &n.cudaFn,
		"synbit_free": &n.freeFn,
	} {
		cname := C.CString(name)
		*target = C.dlsym(handle, cname)
		C.free(unsafe.Pointer(cname))
		if *target == nil {
			return nil, fmt.Errorf("synbit core: %s: missing %s", path, name)
		}
	}
	return n, nil
}

func (n *native) request(input *byte) (string, error) {
	return n.take(C.call_request(n.requestFn, (*C.char)(unsafe.Pointer(input))))
}

func (n *native) run(input *byte, buffers, lens unsafe.Pointer, count uintptr, out unsafe.Pointer, threads uintptr) (string, error) {
	return n.take(C.call_run(n.runFn, (*C.char)(unsafe.Pointer(input)), buffers, lens, C.size_t(count), out, C.size_t(threads)))
}

func (n *native) resident(cuda bool, input *byte, data unsafe.Pointer, words uintptr) (string, error) {
	entry := n.vulkanFn
	if cuda {
		entry = n.cudaFn
	}
	return n.take(C.call_resident(entry, (*C.char)(unsafe.Pointer(input)), data, C.size_t(words)))
}

// take copies a reply string returned by the core and frees it.
func (n *native) take(r *C.char) (string, error) {
	if r == nil {
		return "", errors.New("synbit core: null reply")
	}
	s := C.GoString(r)
	C.call_free(n.freeFn, r)
	return s, nil
}
