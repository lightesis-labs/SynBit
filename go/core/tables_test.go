package core

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// The answers are recomputed here in plain Go.

func TestSessionSortAndTake(t *testing.T) { onSessions(t, sessionSortAndTake) }

func sessionSortAndTake(t *testing.T, _ *Library, s *Session) {
	for _, n := range []int{0, 1, 9, 5000} {
		values := make([]float32, n)
		random := rand.New(rand.NewPCG(1, uint64(n)))
		for i := range values {
			values[i] = float32(random.IntN(n/3+1)) - float32(n/6)
		}
		if n > 4 {
			values[1], values[2], values[3] = float32(math.NaN()), float32(math.Copysign(0, -1)), float32(math.Inf(1))
		}
		card, err := s.Upload(Words(values))
		if err != nil {
			t.Fatal(err)
		}
		for _, descending := range []bool{false, true} {
			want := make([]int32, n)
			for i := range want {
				want[i] = int32(i)
			}
			slices.SortStableFunc(want, func(a, b int32) int {
				x, y := values[a], values[b]
				switch nx, ny := x != x, y != y; { // NaN last in both directions
				case nx || ny:
					return cmp.Compare(flag(nx), flag(ny))
				case descending:
					return cmp.Compare(y, x)
				default:
					return cmp.Compare(x, y)
				}
			})
			order, err := s.Argsort(card, Float32, descending)
			if err != nil {
				t.Fatal(err)
			}
			equalWords(t, s, order, Words(want), "argsort")
			sorted, err := s.Sort(card, Float32, descending)
			if err != nil {
				t.Fatal(err)
			}
			taken, err := s.Take(card, order, nil)
			if err != nil {
				t.Fatal(err)
			}
			wanted := make([]float32, n)
			for i, j := range want {
				wanted[i] = values[j]
			}
			equalWords(t, s, sorted, Words(wanted), "sort")
			equalWords(t, s, taken, Words(wanted), "take")
			for _, b := range []*Buffer{order, sorted, taken} {
				if err := s.Free(b); err != nil {
					t.Fatal(err)
				}
			}
		}
	}

	values, err := s.Upload(Words([]int32{4, 5}))
	if err != nil {
		t.Fatal(err)
	}
	rows, err := s.Upload(Words([]int32{1, -1}))
	if err != nil {
		t.Fatal(err)
	}
	fill := I32(99)
	filled, err := s.Take(values, rows, &fill)
	if err != nil {
		t.Fatal(err)
	}
	equalWords(t, s, filled, Words([]int32{5, 99}), "take with fill")
	if _, err := s.Take(values, rows, nil); err == nil || !strings.Contains(err.Error(), "out of bounds") {
		t.Fatalf("a negative row without fill: %v", err)
	}
	// the session still works, and an empty result of Run can be given on
	if _, err := s.Sort(values, Int32, false); err != nil {
		t.Fatal(err)
	}
}

func TestSessionGroupAndJoin(t *testing.T) { onSessions(t, sessionGroupAndJoin) }

func sessionGroupAndJoin(t *testing.T, _ *Library, s *Session) {
	const n, m = 3000, 200
	random := rand.New(rand.NewPCG(2, 3))
	keys, values := make([]int32, n), make([]int32, n)
	for i := range keys {
		keys[i], values[i] = int32(random.IntN(150)-50), int32(random.IntN(1000)-500)
	}
	right := make([]int32, m)
	for i := range right {
		right[i] = int32(random.IntN(150) - 50)
	}
	upload := func(data []int32) *Buffer {
		b, err := s.Upload(Words(data))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	dKeys, dValues, dRight := upload(keys), upload(values), upload(right)

	groups, err := s.GroupBy(dKeys, Int32, dValues, Int32, Add, Max)
	if err != nil {
		t.Fatal(err)
	}
	members := map[int32][]int32{}
	for i, k := range keys {
		members[k] = append(members[k], values[i])
	}
	var key, count, sum, largest []int32
	for k := range members {
		key = append(key, k)
	}
	slices.Sort(key)
	for _, k := range key {
		total := int32(0)
		for _, v := range members[k] {
			total += v
		}
		count, sum, largest = append(count, int32(len(members[k]))), append(sum, total), append(largest, slices.Max(members[k]))
	}
	equalWords(t, s, groups.Key, Words(key), "keys")
	equalWords(t, s, groups.Count, Words(count), "counts")
	equalWords(t, s, groups.Add, Words(sum), "sums")
	equalWords(t, s, groups.Max, Words(largest), "maxima")
	if groups.Min != nil {
		t.Fatal("a fold that was not asked for")
	}
	if distinct, err := s.GroupBy(dKeys, Int32, nil, ""); err != nil || distinct.Key.Words() != len(key) {
		t.Fatalf("distinct keys: %v", err)
	}

	for _, keepLeft := range []bool{false, true} {
		var wantLeft, wantRight []int32
		for i, k := range keys {
			matched := false
			for j, r := range right {
				if k == r {
					wantLeft, wantRight, matched = append(wantLeft, int32(i)), append(wantRight, int32(j)), true
				}
			}
			if keepLeft && !matched {
				wantLeft, wantRight = append(wantLeft, int32(i)), append(wantRight, -1)
			}
		}
		left, rights, err := s.Join(dKeys, dRight, Int32, keepLeft)
		if err != nil {
			t.Fatal(err)
		}
		equalWords(t, s, left, Words(wantLeft), "left rows")
		equalWords(t, s, rights, Words(wantRight), "right rows")
	}

	none := upload(nil)
	left, rights, err := s.Join(dKeys, none, Int32, false)
	if err != nil || left.Words() != 0 || rights.Words() != 0 {
		t.Fatalf("join with nothing: %v", err)
	}
	equalWords(t, s, left, nil, "empty result")
	sorted, err := s.Sort(left, Int32, false)
	if err != nil || sorted.Words() != 0 {
		t.Fatalf("sort of an empty result: %v", err)
	}

	for name, err := range map[string]error{
		"short values": second(s.GroupBy(dKeys, Int32, dRight, Int32, Add)),
		"values alone": second(s.GroupBy(dKeys, Int32, dValues, Int32)),
		"bad fold":     second(s.GroupBy(dKeys, Int32, dValues, Int32, "mean")),
		"bad type":     second(s.Sort(dKeys, "i64", false)),
		"freed":        freedSort(s, upload([]int32{1})),
		"nil":          second(s.Sort(nil, Int32, false)),
	} {
		if err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func second[T any](_ T, err error) error { return err }

func freedSort(s *Session, b *Buffer) error {
	if err := s.Free(b); err != nil {
		return nil
	}
	return second(s.Sort(b, Int32, false))
}

func flag(b bool) int {
	if b {
		return 1
	}
	return 0
}

func equalWords(t *testing.T, s *Session, b *Buffer, want []uint32, what string) {
	t.Helper()
	got := make([]uint32, b.Words())
	if err := s.Download(b, got); err != nil {
		t.Fatal(what, ": ", err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("%s differ: %d words, want %d", what, len(got), len(want))
	}
}
