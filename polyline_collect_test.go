package cp_test

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"testing"
	"time"

	cp "github.com/jakecoffman/cp/v2"
)

// ---------------------------------------------------------------------------
// Differential oracle: the pre-optimization cp.PolyLineCollectSegment body.
// FindEnds/FindStarts/Join/Enqueue are the original implementations, so this
// is a faithful copy of the old O(n^2) collection semantics.
// ---------------------------------------------------------------------------

func refCollectSegment(v0, v1 cp.Vector, pls *cp.PolyLineSet) {
	before := pls.FindEnds(v0)
	after := pls.FindStarts(v1)

	if before >= 0 && after >= 0 {
		if before == after {
			pls.Lines[before].Push(v1)
		} else {
			pls.Join(before, after)
		}
	} else if before >= 0 {
		pls.Lines[before].Push(v1)
	} else if after >= 0 {
		pls.Lines[after].Enqueue(v0)
	} else {
		pls.Push(&cp.PolyLine{Verts: []cp.Vector{v0, v1}})
	}
}

type segment struct{ v0, v1 cp.Vector }

func normalizeLines(pls *cp.PolyLineSet) [][]cp.Vector {
	out := make([][]cp.Vector, len(pls.Lines))
	for i, l := range pls.Lines {
		out[i] = append([]cp.Vector(nil), l.Verts...)
	}
	return out
}

func collectAll(segs []segment, useRef bool) *cp.PolyLineSet {
	pls := &cp.PolyLineSet{}
	for _, s := range segs {
		if useRef {
			refCollectSegment(s.v0, s.v1, pls)
		} else {
			cp.PolyLineCollectSegment(s.v0, s.v1, pls)
		}
	}
	return pls
}

func assertSameOutput(t *testing.T, segs []segment, msg string) {
	t.Helper()
	old := normalizeLines(collectAll(segs, true))
	new := normalizeLines(collectAll(segs, false))
	if !reflect.DeepEqual(old, new) {
		t.Fatalf("%s: optimized output differs from reference\nold=%v\nnew=%v", msg, old, new)
	}
}

// makeDisjointSegments returns n mutually disjoint segments: every endpoint
// coordinate is unique across the whole stream.
func makeDisjointSegments(n int) []segment {
	segs := make([]segment, n)
	for i := 0; i < n; i++ {
		x := float64(i * 3)
		segs[i] = segment{
			v0: cp.Vector{X: x, Y: 0},
			v1: cp.Vector{X: x + 1, Y: 1},
		}
	}
	return segs
}

// makeChain returns the directed segments of an open polyline through pts.
func makeChain(pts []cp.Vector) []segment {
	out := make([]segment, 0, len(pts)-1)
	for i := 0; i+1 < len(pts); i++ {
		out = append(out, segment{v0: pts[i], v1: pts[i+1]})
	}
	return out
}

func chainPoints(c, n int) []cp.Vector {
	pts := make([]cp.Vector, n)
	for j := range pts {
		// Globally unique coordinates across chains and positions.
		pts[j] = cp.Vector{X: float64(c*10000 + j*7), Y: float64(j*13 + c*101)}
	}
	return pts
}

// TestAcceptanceFourShuffledChains is the required functional acceptance:
// four chains whose segments arrive shuffled; chain 1 is fed in exact reverse
// segment order (reverse-order arrival) while every segment keeps its forward
// orientation, so the assembled vertex order must be the designed one.
func TestAcceptanceFourShuffledChains(t *testing.T) {
	rng := rand.New(rand.NewSource(336))

	var all []segment
	var want [][]cp.Vector
	for c := 0; c < 4; c++ {
		pts := chainPoints(c, 7) // 6 segments per chain
		want = append(want, pts)
		cs := makeChain(pts)
		if c == 1 {
			// Exact reverse arrival of the whole chain's segments.
			for i, j := 0, len(cs)-1; i < j; i, j = i+1, j-1 {
				cs[i], cs[j] = cs[j], cs[i]
			}
		}
		all = append(all, cs...)
	}

	// Shuffle the pooled segments with a fixed seed.
	rng.Shuffle(len(all), func(i, j int) { all[i], all[j] = all[j], all[i] })

	pls := collectAll(all, false)
	if len(pls.Lines) != 4 {
		t.Fatalf("want 4 polylines, got %d: %v", len(pls.Lines), normalizeLines(pls))
	}

	got := normalizeLines(pls)
	// Match each output line to its designed chain by its first vertex.
	byStart := map[cp.Vector][]cp.Vector{}
	for _, l := range got {
		byStart[l[0]] = l
	}
	for c, pts := range want {
		gotLine, ok := byStart[pts[0]]
		if !ok {
			t.Fatalf("chain %d start %v not found; lines=%v", c, pts[0], got)
		}
		if !reflect.DeepEqual(gotLine, pts) {
			t.Fatalf("chain %d vertex order mismatch\nwant %v\ngot  %v", c, pts, gotLine)
		}
	}

	// And it must be exactly what the reference implementation produces.
	assertSameOutput(t, all, "four shuffled chains")
}

// TestTwoChainJoin covers two existing chains joined by a bridging segment,
// with all pieces arriving out of order.
func TestTwoChainJoin(t *testing.T) {
	p := []cp.Vector{{0, 0}, {1, 1}, {2, 0}, {3, 1}, {4, 0}}      // ends at X=(4,0)
	q := []cp.Vector{{10, 0}, {11, 1}, {12, 0}, {13, 1}, {14, 0}} // starts at Y=(10,0)
	bridge := segment{v0: p[len(p)-1], v1: q[0]}

	var all []segment
	all = append(all, makeChain(p)...)
	qs := makeChain(q)
	// Reverse the Q chain arrival.
	for i, j := 0, len(qs)-1; i < j; i, j = i+1, j-1 {
		qs[i], qs[j] = qs[j], qs[i]
	}
	all = append(all, qs...)
	all = append(all, bridge)

	rng := rand.New(rand.NewSource(7))
	rng.Shuffle(len(all), func(i, j int) { all[i], all[j] = all[j], all[i] })

	pls := collectAll(all, false)
	if len(pls.Lines) != 1 {
		t.Fatalf("want 1 joined polyline, got %d: %v", len(pls.Lines), normalizeLines(pls))
	}
	want := append(append([]cp.Vector(nil), p...), q...)
	if got := pls.Lines[0].Verts; !reflect.DeepEqual(got, want) {
		t.Fatalf("joined sequence mismatch\nwant %v\ngot  %v", want, got)
	}
	// The bridging edge X->Y must be the seam.
	seam := [2]cp.Vector{p[len(p)-1], q[0]}
	found := false
	for i := 0; i+1 < len(pls.Lines[0].Verts); i++ {
		if pls.Lines[0].Verts[i] == seam[0] && pls.Lines[0].Verts[i+1] == seam[1] {
			found = true
		}
	}
	if !found {
		t.Fatalf("bridge seam %v not present in %v", seam, pls.Lines[0].Verts)
	}
	assertSameOutput(t, all, "two-chain join")
}

// TestClosedLoopShuffled covers cycle segments arriving in random order,
// including the closing edge; the result must be one closed polyline whose
// directed edge multiset is exactly the cycle.
func TestClosedLoopShuffled(t *testing.T) {
	cycle := []cp.Vector{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {3, 7}, {7, 7}}
	var edges []segment
	for i := 0; i < len(cycle); i++ {
		edges = append(edges, segment{v0: cycle[i], v1: cycle[(i+1)%len(cycle)]})
	}
	rng := rand.New(rand.NewSource(99))
	rng.Shuffle(len(edges), func(i, j int) { edges[i], edges[j] = edges[j], edges[i] })

	pls := collectAll(edges, false)
	if len(pls.Lines) != 1 {
		t.Fatalf("want 1 closed polyline, got %d: %v", len(pls.Lines), normalizeLines(pls))
	}
	line := pls.Lines[0]
	if !line.IsClosed() {
		t.Fatalf("expected closed polyline: %v", line.Verts)
	}
	if len(line.Verts) != len(cycle)+1 {
		t.Fatalf("closed line should repeat the first vertex once: len=%d verts=%v", len(line.Verts), line.Verts)
	}

	// Multiset of directed consecutive edges must equal the input cycle edges.
	type edgeKey struct{ a, b cp.Vector }
	wantEdges := map[edgeKey]int{}
	for _, e := range edges {
		wantEdges[edgeKey{e.v0, e.v1}]++
	}
	gotEdges := map[edgeKey]int{}
	for i := 0; i+1 < len(line.Verts); i++ {
		gotEdges[edgeKey{line.Verts[i], line.Verts[i+1]}]++
	}
	if !reflect.DeepEqual(wantEdges, gotEdges) {
		t.Fatalf("cycle edge multiset mismatch\nwant %v\ngot  %v", wantEdges, gotEdges)
	}
	assertSameOutput(t, edges, "closed loop")
}

// TestReverseOrderLongChain verifies head-insertion assembly at scale:
// segments of one long chain arrive from the tail toward the head.
func TestReverseOrderLongChain(t *testing.T) {
	const n = 4000
	pts := make([]cp.Vector, n+1)
	for i := range pts {
		pts[i] = cp.Vector{X: float64(i), Y: float64(i % 7)}
	}
	segs := makeChain(pts)
	// Reverse segment order: last edge first, first edge last.
	for i, j := 0, len(segs)-1; i < j; i, j = i+1, j-1 {
		segs[i], segs[j] = segs[j], segs[i]
	}

	pls := collectAll(segs, false)
	if len(pls.Lines) != 1 {
		t.Fatalf("want 1 chain, got %d", len(pls.Lines))
	}
	if !reflect.DeepEqual(pls.Lines[0].Verts, pts) {
		got := pls.Lines[0].Verts
		t.Fatalf("reverse chain order mismatch: len want %d got %d; first divergence", len(pts), len(got))
	}
	assertSameOutput(t, segs, "reverse long chain")
}

// TestCollectAmbiguousDuplicateTips covers several live chains sharing one tip
// coordinate. The first-line-wins scan selects the map owner chain for a join,
// that chain is absorbed/removed, and the shared coordinate is matched again
// afterwards: the collector must keep stitching the surviving chain rather
// than a stale pointer to the removed one.
func TestCollectAmbiguousDuplicateTips(t *testing.T) {
	X := cp.Vector{X: 0, Y: 0}
	A := cp.Vector{X: 1, Y: 0}
	A2 := cp.Vector{X: 2, Y: 0}
	A3 := cp.Vector{X: 3, Y: 0}
	B := cp.Vector{X: 0, Y: 1}
	B2 := cp.Vector{X: 0, Y: 2}
	C := cp.Vector{X: 10, Y: 10}
	E := cp.Vector{X: 11, Y: 11}
	Y := cp.Vector{X: 20, Y: 20}
	D := cp.Vector{X: 4, Y: 0}

	segs := []segment{
		{v0: X, v1: A},   // L1 = [X,A]
		{v0: A, v1: A2},  // L1 extends
		{v0: X, v1: B},   // L2 = [X,B]; X is now a duplicate start tip
		{v0: B, v1: B2},  // L2 extends
		{v0: A2, v1: A3}, // L1 extends again; re-registers X as map owner
		{v0: C, v1: E},   // L3 = [C,E]
		{v0: E, v1: X},   // join L3(end E) with L1(start X, first scan winner); L1 absorbed
		{v0: Y, v1: X},   // must prepend Y to surviving L2, not the removed L1
		{v0: A3, v1: D},  // extend the merged L3 chain at its end
	}

	assertSameOutput(t, segs, "ambiguous duplicate tips")

	pls := collectAll(segs, false)
	wantLines := [][]cp.Vector{
		{Y, X, B, B2},
		{C, E, X, A, A2, A3, D},
	}
	if got := normalizeLines(pls); !reflect.DeepEqual(got, wantLines) {
		t.Fatalf("ambiguous-tip final lines mismatch\nwant %v\ngot  %v", wantLines, got)
	}
}

// TestCollectDifferentialRandom fuzzes the optimized entry against the exact
// reference on random streams: random chains, random delivery order and
// random segment orientation, plus frequent shared/duplicate endpoints.
func TestCollectDifferentialRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(20261202))
	for iter := 0; iter < 500; iter++ {
		var segs []segment
		// 1-8 random chains of random length.
		for c := 0; c < 1+rng.Intn(8); c++ {
			nv := 2 + rng.Intn(10)
			pts := make([]cp.Vector, nv)
			baseX := rng.Float64() * 1000
			baseY := rng.Float64() * 1000
			for j := range pts {
				// Often reuse an earlier coordinate to create ambiguous
				// shared endpoints and self-touching chains.
				if j > 0 && rng.Intn(3) == 0 {
					pts[j] = pts[rng.Intn(j)]
				} else {
					pts[j] = cp.Vector{X: baseX + float64(j)*3 + rng.Float64(), Y: baseY + float64(j%3)*5 + rng.Float64()}
				}
			}
			cs := makeChain(pts)
			for _, s := range cs {
				if rng.Intn(2) == 0 {
					segs = append(segs, segment{v0: s.v1, v1: s.v0})
				} else {
					segs = append(segs, s)
				}
			}
		}
		rng.Shuffle(len(segs), func(i, j int) { segs[i], segs[j] = segs[j], segs[i] })
		assertSameOutput(t, segs, fmt.Sprintf("random iter %d", iter))
	}
}

// TestPolyLineSetPublicMethodsStillWork exercises the exported helper API that
// the optimization must not break.
func TestPolyLineSetPublicMethodsStillWork(t *testing.T) {
	pls := &cp.PolyLineSet{}
	a := &cp.PolyLine{Verts: []cp.Vector{{0, 0}, {1, 1}}}
	b := &cp.PolyLine{Verts: []cp.Vector{{2, 2}, {3, 3}}}
	pls.Push(a)
	pls.Push(b)
	if i := pls.FindEnds(cp.Vector{1, 1}); i != 0 {
		t.Fatalf("FindEnds = %d, want 0", i)
	}
	if i := pls.FindStarts(cp.Vector{2, 2}); i != 1 {
		t.Fatalf("FindStarts = %d, want 1", i)
	}
	pls.Join(0, 1)
	if len(pls.Lines) != 1 || !reflect.DeepEqual(pls.Lines[0].Verts, []cp.Vector{{0, 0}, {1, 1}, {2, 2}, {3, 3}}) {
		t.Fatalf("Join broken: %v", normalizeLines(pls))
	}
	p := &cp.PolyLine{}
	p.Push(cp.Vector{1, 2})
	p.Enqueue(cp.Vector{0, 0})
	if !reflect.DeepEqual(p.Verts, []cp.Vector{{0, 0}, {1, 2}}) {
		t.Fatalf("Push/Enqueue broken: %v", p.Verts)
	}
}

// ---------------------------------------------------------------------------
// Fixed-scale staircase timing: 1万 / 2万 / 4万 disjoint segments.
// Prints the comparison table; correctness is asserted at every scale.
// ---------------------------------------------------------------------------

func timedCollect(segs []segment, ref bool) (time.Duration, *cp.PolyLineSet) {
	start := time.Now()
	pls := collectAll(segs, ref)
	return time.Since(start), pls
}

func TestPolyLineCollectScaleStaircase(t *testing.T) {
	scales := []int{10000, 20000, 40000}
	var oldPrev, newPrev time.Duration
	t.Logf("%-8s %-14s %-12s %-12s %-10s", "N", "old", "new", "old/new", "new ns/segment")
	for _, n := range scales {
		segs := makeDisjointSegments(n)

		oldDur, oldSet := timedCollect(segs, true)
		newDur, newSet := timedCollect(segs, false)

		if len(oldSet.Lines) != n || len(newSet.Lines) != n {
			t.Fatalf("n=%d: line counts old=%d new=%d", n, len(oldSet.Lines), len(newSet.Lines))
		}
		for i, s := range segs {
			if !reflect.DeepEqual(newSet.Lines[i].Verts, []cp.Vector{s.v0, s.v1}) {
				t.Fatalf("n=%d segment %d output mismatch: %v", n, i, newSet.Lines[i].Verts)
			}
		}

		speedup := float64(oldDur) / float64(newDur)
		nsPerSeg := float64(newDur) / float64(n)
		oldScale, newScale := "-", "-"
		if oldPrev > 0 {
			oldScale = fmt.Sprintf("%.2fx", float64(oldDur)/float64(oldPrev))
			newScale = fmt.Sprintf("%.2fx", float64(newDur)/float64(newPrev))
		}
		t.Logf("%-8d %-14s %-12s %-12.1fx %-10.0f  (old doubling %s, new doubling %s)",
			n, oldDur.String(), newDur.String(), speedup, nsPerSeg, oldScale, newScale)
		oldPrev, newPrev = oldDur, newDur

		// Generous regression guard: the indexed collector must stay near
		// linear and comfortably handle 40k segments in a test environment.
		if n == 40000 && newDur > 2*time.Second {
			t.Fatalf("new collector too slow at 40k disjoint segments: %v", newDur)
		}
	}
}

// ---------------------------------------------------------------------------
// Benchmarks (run with: go test -run=^$ -bench=. -benchtime=200x)
// ---------------------------------------------------------------------------

var benchSink *cp.PolyLineSet

func benchmarkDisjoint(b *testing.B, n int, ref bool) {
	segs := makeDisjointSegments(n)
	b.ResetTimer()
	for k := 0; k < b.N; k++ {
		pls := &cp.PolyLineSet{}
		for _, s := range segs {
			if ref {
				refCollectSegment(s.v0, s.v1, pls)
			} else {
				cp.PolyLineCollectSegment(s.v0, s.v1, pls)
			}
		}
		benchSink = pls
	}
}

func BenchmarkPolyLineCollectDisjoint(b *testing.B) {
	for _, n := range []int{10000, 20000, 40000} {
		b.Run(fmt.Sprintf("new-%d", n), func(b *testing.B) { benchmarkDisjoint(b, n, false) })
		b.Run(fmt.Sprintf("old-%d", n), func(b *testing.B) { benchmarkDisjoint(b, n, true) })
	}
}

func benchmarkReverseChain(b *testing.B, n int, ref bool) {
	pts := make([]cp.Vector, n+1)
	for i := range pts {
		pts[i] = cp.Vector{X: float64(i), Y: float64(i % 7)}
	}
	segs := makeChain(pts)
	for i, j := 0, len(segs)-1; i < j; i, j = i+1, j-1 {
		segs[i], segs[j] = segs[j], segs[i]
	}
	b.ResetTimer()
	for k := 0; k < b.N; k++ {
		pls := &cp.PolyLineSet{}
		for _, s := range segs {
			if ref {
				refCollectSegment(s.v0, s.v1, pls)
			} else {
				cp.PolyLineCollectSegment(s.v0, s.v1, pls)
			}
		}
		benchSink = pls
	}
}

func BenchmarkPolyLineCollectReverseChain(b *testing.B) {
	b.Run("new-4000", func(b *testing.B) { benchmarkReverseChain(b, 4000, false) })
	b.Run("old-4000", func(b *testing.B) { benchmarkReverseChain(b, 4000, true) })
}

// TestMarchingIntegrationEquivalence drives the real marching-squares pipeline
// (which invokes the collector with swapped endpoints through seg()) and
// compares the optimized entry against the reference collector.
func TestMarchingIntegrationEquivalence(t *testing.T) {
	bb := cp.NewBB(0, 0, 100, 100)

	// Hard/aliased terrain: a rectangular plateau merging with a circular hill.
	hardSample := func(p cp.Vector) float64 {
		v := 0.0
		if p.X >= 10 && p.X <= 60 && p.Y >= 10 && p.Y <= 60 {
			v = 1
		}
		if p.Sub(cp.Vector{X: 75, Y: 70}).Length() < 20 {
			v = 1
		}
		return v
	}
	// Soft/anti-aliased terrain: smooth radial field.
	softSample := func(p cp.Vector) float64 {
		d := p.Sub(cp.Vector{X: 50, Y: 50}).Length()
		return math.Max(0, 1-d/45)
	}

	refFn := func(v0, v1 cp.Vector, p *cp.PolyLineSet) { refCollectSegment(v0, v1, p) }

	cases := []struct {
		name   string
		hard   bool
		sample cp.MarchSampleFunc
	}{
		{"hard-terrain", true, hardSample},
		{"soft-hill", false, softSample},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var oldSet, newSet *cp.PolyLineSet
			if tc.hard {
				oldSet = cp.MarchHard(bb, 120, 120, 0.5, refFn, tc.sample)
				newSet = cp.MarchHard(bb, 120, 120, 0.5, cp.PolyLineCollectSegment, tc.sample)
			} else {
				oldSet = cp.MarchSoft(bb, 120, 120, 0.5, refFn, tc.sample)
				newSet = cp.MarchSoft(bb, 120, 120, 0.5, cp.PolyLineCollectSegment, tc.sample)
			}
			if !reflect.DeepEqual(normalizeLines(oldSet), normalizeLines(newSet)) {
				t.Fatalf("marching %s output differs from reference", tc.name)
			}
			if len(newSet.Lines) == 0 {
				t.Fatalf("marching %s produced no polylines", tc.name)
			}
			totalVerts, closed := 0, 0
			for _, line := range newSet.Lines {
				if len(line.Verts) < 2 {
					t.Fatalf("degenerate line: %v", line.Verts)
				}
				totalVerts += len(line.Verts)
				if line.IsClosed() {
					closed++
				}
			}
			t.Logf("%s: %d polylines, %d vertices, %d closed", tc.name, len(newSet.Lines), totalVerts, closed)
		})
	}
}
