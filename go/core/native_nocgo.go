//go:build !windows && !cgo

package core

import (
	"errors"
	"unsafe"
)

// Outside Windows the core is opened with dlopen, which needs cgo.
type native struct{}

func loadNative(string) (*native, error) {
	return nil, errors.New("synbit core: this build has cgo disabled; build with CGO_ENABLED=1 to load the core library")
}

func (*native) request(*byte) (string, error) { panic("unreachable") }

func (*native) run(*byte, unsafe.Pointer, unsafe.Pointer, uintptr, unsafe.Pointer, uintptr) (string, error) {
	panic("unreachable")
}

func (*native) resident(bool, *byte, unsafe.Pointer, uintptr) (string, error) { panic("unreachable") }
