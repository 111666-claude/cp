package cp

// Indexed implementation of PolyLineCollectSegment.
//
// The original collector scanned every existing polyline's last/first vertex
// for each incoming segment (FindEnds/FindStarts), which is O(k) per segment
// and O(n^2) overall for a stream of many disjoint segments: doubling the
// segment count cost roughly four times the work. Front insertion also copied
// the whole vertex slice on every reverse-order attachment.
//
// This implementation keeps the same observable state in PolyLineSet.Lines
// (same polyline order evolution and the same vertex sequences) but:
//
//   - maps each live chain's current start/end coordinates to its chain in
//     expected O(1) lookup time;
//   - counts how many chains share a tip coordinate and falls back to the
//     original first-line-wins linear scan only for ambiguous coordinates,
//     so duplicate/shared endpoints keep the exact historical tie-break;
//   - stores each chain's vertices in a contiguous buffer with reserved head
//     slack, making front insertion amortized O(1) instead of O(len(chain));
//   - merges two chains by concatenating their buffers and removes the
//     absorbed line with the same slice-shift idiom as PolyLineSet.Join.

// polylineBuffer is a contiguous Vector array whose logical vertices are
// data[lo:hi]. Free slots before lo allow O(1) front insertion; free slots
// after hi allow O(1) back insertion until the array fills, at which point it
// grows geometrically.
type polylineBuffer struct {
	data []Vector
	lo   int
	hi   int
}

const polylineBufferSlack = 8

func newPolylineBuffer(v0, v1 Vector) *polylineBuffer {
	// Start exactly sized: streams of disjoint segments never grow their
	// buffer, so reserving large slack here would waste an allocation per
	// segment. grow() adds geometric head/tail room on the first insertion.
	data := make([]Vector, 2)
	data[0] = v0
	data[1] = v1
	return &polylineBuffer{data: data, lo: 0, hi: 2}
}

// wrapPolylineBuffer adopts an existing vertex slice, copying it into a buffer
// with head/tail slack so subsequent prepends/appends stay cheap.
func wrapPolylineBuffer(verts []Vector) *polylineBuffer {
	n := len(verts)
	head := polylineBufferSlack
	data := make([]Vector, head+n+polylineBufferSlack)
	copy(data[head:head+n], verts)
	return &polylineBuffer{data: data, lo: head, hi: head + n}
}

func (b *polylineBuffer) verts() []Vector {
	return b.data[b.lo:b.hi]
}

// prepend adds v before the logical vertices.
func (b *polylineBuffer) prepend(v Vector) {
	if b.lo > 0 {
		b.lo--
		b.data[b.lo] = v
		return
	}
	b.grow(polylineInsertHead, v)
}

// append adds v after the logical vertices.
func (b *polylineBuffer) append(v Vector) {
	if b.hi < len(b.data) {
		b.data[b.hi] = v
		b.hi++
		return
	}
	b.grow(polylineInsertTail, v)
}

// concat appends all logical vertices of other to b.
func (b *polylineBuffer) concat(other *polylineBuffer) {
	for _, v := range other.data[other.lo:other.hi] {
		b.append(v)
	}
}

const (
	polylineInsertHead = iota
	polylineInsertTail
)

// grow allocates a larger array with fresh head and tail slack, copies the
// current logical vertices into the middle and inserts v on the given side.
// The reserved slack scales with the current length, so repeated growth is
// geometric and total copying over a chain's lifetime is O(n).
func (b *polylineBuffer) grow(side int, v Vector) {
	old := b.data[b.lo:b.hi]
	n := len(old)
	head := n*2 + polylineBufferSlack
	tail := n*2 + polylineBufferSlack

	data := make([]Vector, head+n+tail)
	copy(data[head:head+n], old)

	lo, hi := head, head+n
	switch side {
	case polylineInsertHead:
		lo = head - 1
		data[lo] = v
	case polylineInsertTail:
		data[hi] = v
		hi++
	}
	b.data = data
	b.lo = lo
	b.hi = hi
}

// polylineTipInfo tracks the live chains holding one tip coordinate.
type polylineTipInfo struct {
	// owner is the most recently registered holder. It is authoritative only
	// when count == 1 and the chain's live tip still equals the coordinate;
	// otherwise the collector falls back to a first-line-wins scan.
	owner *PolyLine
	count int
}

// polylineCollectIndex is the endpoint index for one PolyLineSet.
type polylineCollectIndex struct {
	// startTips/endTips map a coordinate to the chains whose first/last
	// vertex is currently that coordinate.
	startTips map[Vector]polylineTipInfo
	endTips   map[Vector]polylineTipInfo

	// buffers backs every live PolyLine in the set with a buffered vertex
	// store supporting cheap both-end insertion.
	buffers map[*PolyLine]*polylineBuffer
}

func newPolylineCollectIndex(pls *PolyLineSet) *polylineCollectIndex {
	ix := &polylineCollectIndex{
		startTips: make(map[Vector]polylineTipInfo),
		endTips:   make(map[Vector]polylineTipInfo),
		buffers:   make(map[*PolyLine]*polylineBuffer),
	}
	for _, line := range pls.Lines {
		if line == nil || len(line.Verts) == 0 {
			continue
		}
		buf := wrapPolylineBuffer(line.Verts)
		line.Verts = buf.verts()
		ix.buffers[line] = buf
		ix.register(line)
	}
	return ix
}

// register records line's current start and end tips.
func (ix *polylineCollectIndex) register(line *PolyLine) {
	verts := line.Verts
	if len(verts) == 0 {
		return
	}
	start := verts[0]
	end := verts[len(verts)-1]

	info := ix.startTips[start]
	info.count++
	info.owner = line
	ix.startTips[start] = info

	info = ix.endTips[end]
	info.count++
	info.owner = line
	ix.endTips[end] = info
}

// unregister removes line's current start and end tips from the counts.
// The entry is deleted when the coordinate loses its last holder; with
// multiple holders the lookup path uses the authoritative scan.
func (ix *polylineCollectIndex) unregister(line *PolyLine) {
	verts := line.Verts
	if len(verts) == 0 {
		return
	}
	start := verts[0]
	end := verts[len(verts)-1]

	if info, ok := ix.startTips[start]; ok {
		info.count--
		if info.count <= 0 {
			delete(ix.startTips, start)
		} else {
			// Drop an owner reference to this line so a stale pointer to a
			// removed/retired chain can never pass the count==1 fast path;
			// the lookup then uses the authoritative first-line-wins scan.
			if info.owner == line {
				info.owner = nil
			}
			ix.startTips[start] = info
		}
	}

	if info, ok := ix.endTips[end]; ok {
		info.count--
		if info.count <= 0 {
			delete(ix.endTips, end)
		} else {
			if info.owner == line {
				info.owner = nil
			}
			ix.endTips[end] = info
		}
	}
}

func (ix *polylineCollectIndex) buffer(line *PolyLine) *polylineBuffer {
	buf := ix.buffers[line]
	if buf == nil {
		buf = wrapPolylineBuffer(line.Verts)
		ix.buffers[line] = buf
		line.Verts = buf.verts()
	}
	return buf
}

// findEnd returns the line whose last vertex equals v, matching
// PolyLineSet.FindEnds (first line in slice order wins for duplicates).
func (ix *polylineCollectIndex) findEnd(pls *PolyLineSet, v Vector) *PolyLine {
	info, ok := ix.endTips[v]
	if !ok || info.count == 0 {
		return nil
	}
	if info.count == 1 {
		if line := info.owner; line != nil && len(line.Verts) > 0 &&
			line.Verts[len(line.Verts)-1].Equal(v) {
			return line
		}
	}
	if i := pls.FindEnds(v); i >= 0 {
		return pls.Lines[i]
	}
	return nil
}

// findStart returns the line whose first vertex equals v, matching
// PolyLineSet.FindStarts (first line in slice order wins for duplicates).
func (ix *polylineCollectIndex) findStart(pls *PolyLineSet, v Vector) *PolyLine {
	info, ok := ix.startTips[v]
	if !ok || info.count == 0 {
		return nil
	}
	if info.count == 1 {
		if line := info.owner; line != nil && len(line.Verts) > 0 &&
			line.Verts[0].Equal(v) {
			return line
		}
	}
	if i := pls.FindStarts(v); i >= 0 {
		return pls.Lines[i]
	}
	return nil
}

// removeLine deletes dead from pls.Lines using the same shift-and-reslice
// idiom as PolyLineSet.Join, preserving the historical line ordering.
func removeLine(pls *PolyLineSet, dead *PolyLine) {
	idx := -1
	for i, line := range pls.Lines {
		if line == dead {
			idx = i
			break
		}
	}
	if idx < 0 {
		return
	}
	copy(pls.Lines[idx:], pls.Lines[idx+1:])
	pls.Lines = pls.Lines[:len(pls.Lines)-1]
}

func collectSegmentIndexed(v0, v1 Vector, pls *PolyLineSet) {
	ix := pls.collectIndex
	if ix == nil {
		ix = newPolylineCollectIndex(pls)
		pls.collectIndex = ix
	}

	before := ix.findEnd(pls, v0)
	after := ix.findStart(pls, v1)

	switch {
	case before != nil && after != nil && before == after:
		// The segment closes/loops an existing polyline: append v1, which is
		// conventionally equal to the line's first vertex (the duplicated
		// closing point is retained exactly as the old Push path did).
		ix.unregister(before)
		buf := ix.buffer(before)
		buf.append(v1)
		before.Verts = buf.verts()
		ix.register(before)

	case before != nil && after != nil:
		// Two distinct chains meet: append the after chain to the before
		// chain and remove the absorbed after line.
		ix.unregister(before)
		ix.unregister(after)

		beforeBuf := ix.buffer(before)
		afterBuf := ix.buffer(after)
		beforeBuf.concat(afterBuf)
		before.Verts = beforeBuf.verts()

		removeLine(pls, after)
		delete(ix.buffers, after)

		ix.register(before)

	case before != nil:
		// Extend the chain ending at v0 with v1.
		ix.unregister(before)
		buf := ix.buffer(before)
		buf.append(v1)
		before.Verts = buf.verts()
		ix.register(before)

	case after != nil:
		// Extend the chain starting at v1 with v0 at its head.
		ix.unregister(after)
		buf := ix.buffer(after)
		buf.prepend(v0)
		after.Verts = buf.verts()
		ix.register(after)

	default:
		// No matching tip: start a new two-vertex polyline.
		line := &PolyLine{}
		buf := newPolylineBuffer(v0, v1)
		line.Verts = buf.verts()
		pls.Lines = append(pls.Lines, line)
		ix.buffers[line] = buf
		ix.register(line)
	}
}
