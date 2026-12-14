package core

import (
	"errors"
	"fmt"
	"slices"
)

// Sort, take, group_by and join on arrays a Session keeps on the card. Nothing
// is copied to the host; every result is a new Buffer that the caller frees.

// Type is the element type of a buffer given to a table operation.
type Type string

const (
	Int32   Type = "i32"
	Uint32  Type = "u32"
	Float32 Type = "f32"
)

// Fold combines the values of one group.
type Fold string

const (
	Add Fold = "add"
	Min Fold = "min"
	Max Fold = "max"
)

// Groups has one row per distinct key, in key order. Add, Min and Max are nil
// unless asked for.
type Groups struct {
	Key, Count, Add, Min, Max *Buffer
}

// Argsort returns the Int32 positions that put keys in order; equal keys keep
// their input order. Order is numeric, -0 equals 0 and NaNs come last.
func (s *Session) Argsort(keys *Buffer, kind Type, descending bool) (*Buffer, error) {
	return s.order("argsort", "keys", keys, kind, descending)
}

// Sort returns the values in order (stable).
func (s *Session) Sort(values *Buffer, kind Type, descending bool) (*Buffer, error) {
	return s.order("sort", "values", values, kind, descending)
}

func (s *Session) order(op, name string, in *Buffer, kind Type, descending bool) (*Buffer, error) {
	out, err := s.table(map[string]any{"op": op, "kind": kind, "descending": descending},
		map[string]*Buffer{name: in}, 1, func(ids []uint64) any { return ids[0] })
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// Take returns values[rows] for Int32 rows. With fill, a negative row (a left
// join without a match) gives that word instead of an index error.
func (s *Session) Take(values, rows *Buffer, fill *uint32) (*Buffer, error) {
	out, err := s.table(map[string]any{"op": "take", "fill": fill},
		map[string]*Buffer{"values": values, "rows": rows}, 1, func(ids []uint64) any { return ids[0] })
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// GroupBy groups keys and folds values with each of folds. Give values and at
// least one fold, or neither (values nil). Float sums are folded in a fixed order.
func (s *Session) GroupBy(keys *Buffer, kind Type, values *Buffer, valueKind Type, folds ...Fold) (*Groups, error) {
	if (values != nil) != (len(folds) > 0) {
		return nil, errors.New("synbit core: give both values and folds, or neither")
	}
	names := []string{"key", "count"}
	for _, f := range folds {
		if f != Add && f != Min && f != Max {
			return nil, fmt.Errorf("synbit core: unknown fold %q", f)
		}
		if !slices.Contains(names, string(f)) {
			names = append(names, string(f))
		}
	}
	inputs := map[string]*Buffer{"keys": keys}
	request := map[string]any{"op": "group_by", "kind": kind, "ops": names[2:]}
	if values != nil {
		inputs["values"] = values
		request["values_kind"] = valueKind
	}
	out, err := s.table(request, inputs, len(names), func(ids []uint64) any {
		byName := map[string]uint64{}
		for i, name := range names {
			byName[name] = ids[i]
		}
		return byName
	})
	if err != nil {
		return nil, err
	}
	groups := &Groups{Key: out[0], Count: out[1]}
	for i, name := range names[2:] {
		switch Fold(name) {
		case Add:
			groups.Add = out[i+2]
		case Min:
			groups.Min = out[i+2]
		case Max:
			groups.Max = out[i+2]
		}
	}
	return groups, nil
}

// Join returns the Int32 row numbers of the pairs with equal keys, in left
// order, the matches of one left row in right order. keepLeft also keeps left
// rows without a match, with right row -1.
func (s *Session) Join(left, right *Buffer, kind Type, keepLeft bool) (leftRows, rightRows *Buffer, err error) {
	how := "inner"
	if keepLeft {
		how = "left"
	}
	out, err := s.table(map[string]any{"op": "join", "kind": kind, "how": how},
		map[string]*Buffer{"left": left, "right": right}, 2, func(ids []uint64) any { return ids })
	if err != nil {
		return nil, nil, err
	}
	return out[0], out[1], nil
}

// table sends one table operation: inputs are named buffers of this session,
// shape arranges the ids of the outputs as the core expects them.
func (s *Session) table(request map[string]any, inputs map[string]*Buffer, outputs int,
	shape func([]uint64) any) ([]*Buffer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.usable(); err != nil {
		return nil, err
	}
	for name, b := range inputs {
		if err := s.owns(b); err != nil {
			return nil, err
		}
		request[name] = b.id
	}
	out := make([]*Buffer, outputs)
	ids := make([]uint64, outputs)
	for i := range out {
		out[i] = &Buffer{owner: s, id: s.newID()}
		ids[i] = out[i].id
	}
	request["ctx"], request["out"] = s.ctx, shape(ids)
	var done struct {
		Rows int `json:"rows"`
	}
	if err := s.lib.resident(s.cuda, request, nil, &done); err != nil {
		return nil, err
	}
	for _, b := range out {
		b.words = done.Rows
	}
	return out, nil
}
