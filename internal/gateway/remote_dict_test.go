package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"
	"github.com/yetone/magpie/internal/access"
	"github.com/yetone/magpie/internal/provider"
)

func freshDicts(t *testing.T) {
	oldSent, oldHeld := sentDicts, heldDicts
	sentDicts, heldDicts = newSentBodies(), newKeptBodies()
	t.Cleanup(func() { sentDicts, heldDicts = oldSent, oldHeld })
}

// agentChat is a long agent conversation as it grows, turn by turn: real
// source files read by tools, the model's words, and one screenshot,
// every request the whole of it with the cache mark on its last message,
// as Claude Code sends one.
type agentChat struct {
	sys      string
	messages []map[string]any
	files    [][]byte
	rnd      *rand.Rand
}

func newAgentChat(t testing.TB, seed uint64) *agentChat {
	t.Helper()
	names, _ := filepath.Glob("*.go")
	slices.Sort(names)
	c := &agentChat{rnd: rand.New(rand.NewPCG(seed, seed+1)), sys: strings.Repeat("You are an agent working in a Go repository. Follow the user's instructions. ", 200)}
	for _, n := range names {
		if b, err := os.ReadFile(n); err == nil && len(b) > 2000 {
			c.files = append(c.files, b)
		}
	}
	if len(c.files) < 20 {
		t.Fatalf("only %d source files to read", len(c.files))
	}
	c.rnd.Shuffle(len(c.files), func(i, j int) { c.files[i], c.files[j] = c.files[j], c.files[i] })
	return c
}

// turn adds a tool call and its result (a source file, or the screenshot
// on turn 5), and is the request then.
func (c *agentChat) turn(i int) []byte {
	id := fmt.Sprintf("toolu_%d_%d", c.rnd.Uint32(), i)
	var result any
	if i == 5 {
		img := make([]byte, 300<<10) // a PNG or JPEG is as good as random to a compressor
		for j := range img {
			img[j] = byte(c.rnd.Uint32())
		}
		result = []any{map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": base64.StdEncoding.EncodeToString(img)}}}
	} else {
		f := c.files[i%len(c.files)]
		result = string(f[:min(len(f), 40<<10)])
	}
	c.messages = append(c.messages,
		map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "text", "text": fmt.Sprintf("Let me look at the next file (step %d).", i)},
			map[string]any{"type": "tool_use", "id": id, "name": "Read", "input": map[string]any{"file_path": fmt.Sprintf("/repo/f%d.go", i)}}}},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": id, "content": result}}})
	// the cache mark moves to the last message, as Claude Code's does
	for _, m := range c.messages {
		if parts, ok := m["content"].([]any); ok {
			for _, p := range parts {
				delete(p.(map[string]any), "cache_control")
			}
		}
	}
	last := c.messages[len(c.messages)-1]["content"].([]any)
	last[len(last)-1].(map[string]any)["cache_control"] = map[string]any{"type": "ephemeral"}
	msgs := append([]map[string]any{{"role": "user", "content": "Read the gateway's files and tell me how routing works."}}, c.messages...)
	b, _ := json.Marshal(map[string]any{"model": "office/fake/m1", "max_tokens": 32000, "stream": false, "system": c.sys, "messages": msgs,
		"metadata": map[string]any{"user_id": fmt.Sprintf("session_%d", c.rnd.Uint32())}})
	return b
}

// A long agent conversation, sent to a remote magpie turn by turn: what
// went on the wire as it was, as zstd, and as "dcz" against the body
// before, with two conversations' turns interleaved as two agents send
// them. The numbers go in the commit.
func TestDictSavingOnALongConversation(t *testing.T) {
	freshDicts(t)
	p := provider.Provider{ID: "office", Preset: provider.RemoteMagpiePreset, Key: "rk", Chat: "http://office:3425/v1"}
	a, b := newAgentChat(t, 1), newAgentChat(t, 2)
	var plain, zst, dcz int
	var took time.Duration
	const turns = 60
	for i := range turns {
		for k, c := range []*agentChat{a, b} {
			if k == 1 && i%3 != 0 {
				continue // the second agent sends a turn a third as often
			}
			body := c.turn(i)
			req := httptest.NewRequest("POST", "http://office:3425/v1/messages", nil)
			start := time.Now()
			d, sent := sendDict(p, req, body)
			took += time.Since(start)
			wire, _ := io.ReadAll(req.Body)
			if d == nil {
				t.Fatalf("turn %d: no dictSend", i)
			}
			if i > 0 && d.enc != "dcz" {
				t.Fatalf("turn %d of %d went %q", i, k, d.enc)
			}
			// the other magpie decodes it and keeps it
			if d.enc == "dcz" {
				r := httptest.NewRequest("POST", "/v1/messages", bytes.NewReader(wire))
				r.Header = req.Header.Clone()
				dict := heldDicts.get("s", mustSum(t, r.Header.Get(availableDictHeader)))
				rd, err := dczReader(bytes.NewReader(wire), dict)
				if err != nil {
					t.Fatal(err)
				}
				got, err := io.ReadAll(rd)
				if err != nil || !bytes.Equal(got, body) {
					t.Fatalf("turn %d decoded %d bytes, %v", i, len(got), err)
				}
			}
			sum := heldDicts.put("s", body)
			res := &http.Response{StatusCode: 200, Header: http.Header{KeptBodyHeader: {sfBinary(sum)}}, Body: http.NoBody}
			d.after(req, res, nil, nil)
			plain += len(body)
			zst += len(zstdEncode(body))
			dcz += sent
			if i == turns-1 && k == 0 {
				t.Logf("last request %d bytes plain, %d zstd, %d dcz", len(body), len(zstdEncode(body)), sent)
			}
		}
	}
	t.Logf("%d requests, %d bytes plain, %d zstd (%.2f%%), %d dcz (%.3f%%), dcz encoding %v in all",
		turns+turns/3, plain, zst, 100*float64(zst)/float64(plain), dcz, 100*float64(dcz)/float64(plain), took.Round(time.Millisecond))
	if dcz*20 > plain {
		t.Fatalf("dcz sent %d of %d bytes", dcz, plain)
	}
}

// wireDecoded is a hop's body as the other magpie reads it: a "dcz" one
// against whichever caller's kept body it names.
func wireDecoded(h http.Header, b []byte) []byte {
	var rd io.Reader
	switch h.Get("Content-Encoding") {
	case "zstd":
		d, err := zstd.NewReader(bytes.NewReader(b))
		if err != nil {
			return b
		}
		defer d.Close()
		rd = d
	case "dcz":
		sum, _ := parseSFBinary(h.Get(availableDictHeader))
		var dict []byte
		heldDicts.mu.Lock()
		for _, m := range heldDicts.scopes {
			if el := m[sum]; el != nil {
				dict = el.Value.(*heldDict).body
			}
		}
		heldDicts.mu.Unlock()
		d, err := dczReader(bytes.NewReader(b), dict)
		if err != nil {
			return b
		}
		defer d.Close()
		rd = d
	default:
		return b
	}
	out, err := io.ReadAll(rd)
	if err != nil {
		return b
	}
	return out
}

func mustSum(t *testing.T, v string) bodySum {
	t.Helper()
	s, ok := parseSFBinary(v)
	if !ok {
		t.Fatalf("not a byte sequence: %q", v)
	}
	return s
}

// twoMagpies is a gateway that is both computers' (as the remote turn
// tests have it), the hop between them logged as it went on the wire.
func twoMagpies(t *testing.T) (h http.Handler, vendor, hop *hopLog) {
	t.Helper()
	freshRemoteTurns(t)
	freshDicts(t)
	vendor, hop = &hopLog{}, &hopLog{}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		vendor.add(r)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"id":"msg_%d","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"answer %d"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`, vendor.n(), vendor.n())
	}))
	t.Cleanup(up.Close)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	if err := provider.Save(provider.Provider{ID: "fake", Name: "Fake", Key: "k", Models: []string{"m1"}, Anthropic: up.URL}); err != nil {
		t.Fatal(err)
	}
	h = New().Handler()
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			b := hop.add(r)
			r.Body = io.NopCloser(bytes.NewReader(b))
		}
		h.ServeHTTP(w, r)
	}))
	t.Cleanup(remote.Close)
	if err := provider.Save(provider.Provider{ID: "office", Name: "Office", Preset: provider.RemoteMagpiePreset, Key: "rk", Models: []string{"fake/m1"},
		Chat: remote.URL + "/v1", Responses: remote.URL + "/v1", Anthropic: remote.URL}); err != nil {
		t.Fatal(err)
	}
	return h, vendor, hop
}

func askMessages(t *testing.T, h http.Handler, body []byte) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/messages", bytes.NewReader(body))
	req.RemoteAddr = "127.0.0.1:5555"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-version", "2023-06-01")
	req.Header.Set("User-Agent", "claude-cli/2.1.0 (external, cli)")
	h.ServeHTTP(rec, req)
	return rec
}

// the vendor's request is the agent's: the same messages, whatever way it
// went between the magpies
func sameMessages(t *testing.T, vendor []byte, sent []byte) {
	t.Helper()
	var v, s struct {
		Messages json.RawMessage `json:"messages"`
	}
	json.Unmarshal(vendor, &v)
	json.Unmarshal(sent, &s)
	var vm, sm any
	json.Unmarshal(v.Messages, &vm)
	json.Unmarshal(s.Messages, &sm)
	vb, _ := json.Marshal(vm)
	sb, _ := json.Marshal(sm)
	if len(sb) < 1000 || !bytes.Equal(vb, sb) {
		t.Fatalf("the vendor was sent other messages: %d bytes for %d", len(vb), len(sb))
	}
}

// A long conversation through a remote magpie (gaubeebangeel on X): every
// turn went to the other magpie whole. Now the first goes whole, offered
// kept, and each after it as "dcz" against the one before, a few percent
// of it, and the vendor behind still gets the conversation whole.
func TestRemoteMagpieBodyGoesAgainstTheOneBefore(t *testing.T) {
	h, vendor, hop := twoMagpies(t)
	c := newAgentChat(t, 7)
	for i := range 8 {
		body := c.turn(i)
		if rec := askMessages(t, h, body); rec.Code != 200 || !strings.Contains(rec.Body.String(), "answer") {
			t.Fatalf("turn %d: %d %s", i, rec.Code, rec.Body.String())
		}
		if hop.n() != i+1 || vendor.n() != i+1 {
			t.Fatalf("turn %d: the other magpie asked %d times, the vendor %d", i, hop.n(), vendor.n())
		}
		hd := hop.header(i)
		if hd.Get(KeepBodyHeader) == "" {
			t.Fatalf("turn %d not offered kept: %v", i, hd)
		}
		wire := len(hop.wire(i))
		if i == 0 {
			if hd.Get("Content-Encoding") != "" {
				t.Fatalf("turn 0 went %q to a magpie not yet known to keep bodies", hd.Get("Content-Encoding"))
			}
		} else if hd.Get("Content-Encoding") != "dcz" || hd.Get(availableDictHeader) == "" || i != 5 && wire*4 > len(body) {
			// turn 5's screenshot is new, and as large compressed
			t.Fatalf("turn %d went %q, %d bytes on the wire for %d", i, hd.Get("Content-Encoding"), wire, len(body))
		}
		sameMessages(t, []byte(vendor.raw(i)), body)
		for k := range vendor.header(i) {
			if strings.HasPrefix(strings.ToLower(k), "x-magpie-") || strings.EqualFold(k, availableDictHeader) {
				t.Fatalf("vendor sent %s", k)
			}
		}
		if ce := vendor.header(i).Get("Content-Encoding"); ce != "" {
			t.Fatalf("vendor sent Content-Encoding %q", ce)
		}
	}
}

// The other magpie restarted, and holds no body: the "dcz" turn is
// answered with DictMissHeader before any vendor is asked, and goes again
// whole; the agent never sees it.
func TestRemoteMagpieLostDictionaryResendsWhole(t *testing.T) {
	h, vendor, hop := twoMagpies(t)
	c := newAgentChat(t, 8)
	if rec := askMessages(t, h, c.turn(0)); rec.Code != 200 {
		t.Fatalf("turn 0: %d %s", rec.Code, rec.Body.String())
	}
	heldDicts = newKeptBodies() // a restart
	body := c.turn(1)
	if rec := askMessages(t, h, body); rec.Code != 200 || !strings.Contains(rec.Body.String(), "answer") {
		t.Fatalf("turn 1: %d %s", rec.Code, rec.Body.String())
	}
	if hop.n() != 3 || vendor.n() != 2 {
		t.Fatalf("the other magpie asked %d times, the vendor %d", hop.n(), vendor.n())
	}
	if hop.header(1).Get("Content-Encoding") != "dcz" || hop.header(2).Get("Content-Encoding") != "" || !json.Valid(hop.wire(2)) {
		t.Fatalf("turn 1 went %q then %q, %d bytes", hop.header(1).Get("Content-Encoding"), hop.header(2).Get("Content-Encoding"), len(hop.wire(2)))
	}
	sameMessages(t, []byte(vendor.raw(1)), body)
	// kept again from the whole one: the next turn is a delta again
	if rec := askMessages(t, h, c.turn(2)); rec.Code != 200 {
		t.Fatalf("turn 2: %d", rec.Code)
	}
	if hop.header(3).Get("Content-Encoding") != "dcz" {
		t.Fatalf("turn 2 went %q", hop.header(3).Get("Content-Encoding"))
	}
}

type trackBody struct {
	io.ReadCloser
	read atomic.Int64
}

func (b *trackBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.read.Add(int64(n))
	return n, err
}

// A large "dcz" turn whose dictionary the other magpie lost (restart or
// eviction) used to get Connection: close before its body was read,
// making the socket send a TCP RST while the client was still writing
// and hiding DictMissHeader behind a 502 (#11850). Unlike twoMagpies
// above, this server does not pre-read r.Body before keptBodyRequests
// runs, and asserts that keptBodyRequests drains the full "dcz" body
// without forcing Connection: close before answering 400 + DictMissHeader.
func TestRemoteMagpieLargeDictMissDrainsWithoutReset(t *testing.T) {
	freshRemoteTurns(t)
	freshDicts(t)
	vendor := &hopLog{}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		vendor.add(r)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"id":"msg_%d","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"answer %d"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`, vendor.n(), vendor.n())
	}))
	t.Cleanup(up.Close)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	if err := provider.Save(provider.Provider{ID: "fake", Name: "Fake", Key: "k", Models: []string{"m1"}, Anthropic: up.URL}); err != nil {
		t.Fatal(err)
	}

	h := New().Handler()
	var remotePosts atomic.Int32
	var sawDCZ atomic.Int32
	var dczWireLen atomic.Int64
	var dczDrained atomic.Int64
	var dczConnClose atomic.Bool

	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var tb *trackBody
		isMiss := false
		if r.Method == http.MethodPost {
			remotePosts.Add(1)
			if strings.EqualFold(r.Header.Get("Content-Encoding"), "dcz") {
				if sawDCZ.Add(1) == 1 {
					isMiss = true
					tb = &trackBody{ReadCloser: r.Body}
					r.Body = tb
					dczWireLen.Store(r.ContentLength)
				}
			}
		}
		h.ServeHTTP(w, r)
		if isMiss {
			dczDrained.Store(tb.read.Load())
			dczConnClose.Store(strings.EqualFold(w.Header().Get("Connection"), "close"))
		}
	}))
	t.Cleanup(remote.Close)
	if err := provider.Save(provider.Provider{ID: "office", Name: "Office", Preset: provider.RemoteMagpiePreset, Key: "rk", Models: []string{"fake/m1"},
		Chat: remote.URL + "/v1", Responses: remote.URL + "/v1", Anthropic: remote.URL}); err != nil {
		t.Fatal(err)
	}

	baseImgs := randomImages(11, 200<<10, 1)
	turn0 := imageHistory(baseImgs, "first")
	if rec := askMessages(t, h, turn0); rec.Code != 200 {
		t.Fatalf("turn 0: %d %s", rec.Code, rec.Body.String())
	}

	// Simulate remote restart/eviction while the client still holds turn0.
	heldDicts = newKeptBodies()

	// Add 1.5 MiB of incompressible data so the "dcz" wire body itself is
	// large (> 1 MiB) and would trigger TCP RST if closed unread.
	bigImgs := append(slices.Clone(baseImgs), randomImages(22, 1536<<10, 1)...)
	turn1 := imageHistory(bigImgs, "first", "with big screenshot")
	rec := askMessages(t, h, turn1)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "answer") {
		t.Fatalf("turn 1 after lost dictionary: %d %s", rec.Code, rec.Body.String())
	}
	if wire, drained := dczWireLen.Load(), dczDrained.Load(); wire <= 1<<20 || drained != wire {
		t.Fatalf("dcz miss drained %d of %d wire bytes; leaving bytes unread triggers TCP RST", drained, wire)
	}
	if dczConnClose.Load() {
		t.Fatalf("dcz miss set Connection: close even though body was within drain limit")
	}
	if got := sawDCZ.Load(); got != 1 {
		t.Fatalf("expected 1 dcz attempt before resend, saw %d", got)
	}
	if got := remotePosts.Load(); got != 3 || vendor.n() != 2 {
		t.Fatalf("remote posts=%d (want 3), vendor=%d (want 2)", got, vendor.n())
	}
	sameMessages(t, []byte(vendor.raw(1)), turn1)

	// Turn 1's whole resend was kept, so turn 2 resumes dcz cleanly.
	turn2 := imageHistory(bigImgs, "first", "with big screenshot", "follow up")
	if rec := askMessages(t, h, turn2); rec.Code != 200 {
		t.Fatalf("turn 2: %d %s", rec.Code, rec.Body.String())
	}
	if got := sawDCZ.Load(); got != 2 {
		t.Fatalf("turn 2 did not resume dcz: sawDCZ=%d", got)
	}
}

// A dictionary miss whose body declares a length beyond dictMissDrainBytes
// is not drained: keptBodyRequests closes the connection immediately and
// still answers 400 + DictMissHeader without reading the body.
func TestRemoteMagpieDictMissOverDrainCapCloses(t *testing.T) {
	freshDicts(t)
	h := keptBodyRequests(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Fatal("next handler should not run on dictionary miss")
	}))
	var reads atomic.Int32
	noRead := io.NopCloser(readFunc(func(p []byte) (int, error) {
		reads.Add(1)
		return 0, io.EOF
	}))
	req := httptest.NewRequest("POST", "/v1/messages", noRead)
	req.ContentLength = dictMax * 2 // exceeds dictMissDrainBytes (64 MiB)
	req.RemoteAddr = "10.0.0.2:1"
	req.Header.Set("User-Agent", "magpie/0.1.9999")
	req.Header.Set("Content-Encoding", "dcz")
	req.Header.Set(availableDictHeader, sfBinary(sha256.Sum256([]byte("missing"))))
	req.Header.Set(BodyDigestHeader, sfBinary(sha256.Sum256([]byte("body"))))
	req = req.WithContext(access.WithIdentity(req.Context(), access.Identity{KeyID: "keyA"}))

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest || rec.Header().Get(DictMissHeader) == "" {
		t.Fatalf("got %d %v, want 400 + DictMissHeader", rec.Code, rec.Header())
	}
	if !strings.EqualFold(rec.Header().Get("Connection"), "close") {
		t.Fatalf("Connection=%q, want close when over drain cap", rec.Header().Get("Connection"))
	}
	if reads.Load() != 0 {
		t.Fatalf("over-cap body was read %d times, want 0", reads.Load())
	}
}

type readFunc func([]byte) (int, error)

func (f readFunc) Read(p []byte) (int, error) { return f(p) }

// A "dcz" request hitting an older remote magpie (TCP RST / EOF) or an
// intermediate proxy that turns that reset into an empty-body 502 must
// drop every stale dictionary on the route from before the request
// started, without replaying the request and without dropping a
// dictionary confirmed concurrently after it started (#11850).
func TestRemoteMagpieDictResetDropsStaleAndKeepsNewer(t *testing.T) {
	p := provider.Provider{ID: "office", Preset: provider.RemoteMagpiePreset, Key: "rk", Responses: "https://office.invalid/v1"}
	makeBody := func(tag string, extra string) []byte {
		var b strings.Builder
		for i := range 2500 {
			fmt.Fprintf(&b, "%s message %d ", tag, i)
		}
		return fmt.Appendf(nil, `{"model":"m1","input":"%s","extra":"%s"}`, b.String(), extra)
	}
	body1 := makeBody("alpha", "turn1")
	body2 := makeBody("beta", "turn2")
	body3 := makeBody("alpha", "turn1-more")
	body4 := makeBody("beta", "turn2-after")

	type failCase struct {
		name     string
		err      error
		empty502 bool
	}
	for _, fc := range []failCase{
		{"econnreset", os.NewSyscallError("read", syscall.ECONNRESET), false},
		{"epipe", os.NewSyscallError("write", syscall.EPIPE), false},
		{"wsaeconnreset", os.NewSyscallError("wsasend", syscall.Errno(10054)), false},
		{"wsaeconnaborted", os.NewSyscallError("wsasend", syscall.Errno(10053)), false},
		{"eof", io.EOF, false},
		{"unexpected_eof", io.ErrUnexpectedEOF, false},
		{"proxy_empty_502", nil, true},
	} {
		t.Run(fc.name, func(t *testing.T) {
			freshDicts(t)
			route := prevRoute(p)
			// Pre-seed two stale dictionaries on this route (e.g. two tabs before a remote restart).
			sentDicts.put(route, &sentDict{sum: sha256.Sum256(body1), body: body1, at: anchorsOf(body1), when: time.Now()})
			sentDicts.put(route, &sentDict{sum: sha256.Sum256(body2), body: body2, at: anchorsOf(body2), when: time.Now()})

			s := New()
			var sent []string
			s.client = &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				defer r.Body.Close()
				enc := r.Header.Get("Content-Encoding")
				sent = append(sent, enc)
				if len(sent) == 1 {
					if fc.empty502 {
						return &http.Response{StatusCode: http.StatusBadGateway, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(""))}, nil
					}
					return nil, fc.err
				}
				b, err := io.ReadAll(r.Body)
				if err != nil {
					t.Fatal(err)
				}
				if enc == "zstd" {
					zr, err := zstd.NewReader(bytes.NewReader(b))
					if err != nil {
						t.Fatal(err)
					}
					b, err = io.ReadAll(zr)
					zr.Close()
					if err != nil {
						t.Fatal(err)
					}
				}
				h := http.Header{"Content-Type": {"application/json"}, KeptBodyHeader: {sfBinary(sha256.Sum256(b))}}
				return &http.Response{StatusCode: 200, Header: h, Body: io.NopCloser(strings.NewReader("{}"))}, nil
			})}

			// Call 1: goes as dcz against body1, fails once without replaying.
			res, err := s.forwardOnce(t.Context(), p, provider.Responses, "/responses", body3, http.Header{})
			if fc.empty502 {
				if err != nil || res == nil || res.StatusCode != http.StatusBadGateway {
					t.Fatalf("empty 502: res=%v err=%v", res, err)
				}
				res.Body.Close()
			} else if res != nil || !errors.Is(err, fc.err) {
				t.Fatalf("transport error: res=%v err=%v", res, err)
			}
			if len(sent) != 1 || sent[0] != "dcz" {
				t.Fatalf("call 1 sent %q, want single dcz", sent)
			}

			// Call 2 (matches body2, the OTHER stale dict): must NOT fall into a second dcz failure;
			// both stale dicts were cleared, so call 2 goes cleanly as zstd and gets re-kept.
			res, err = s.forwardOnce(t.Context(), p, provider.Responses, "/responses", body4, http.Header{})
			if err != nil || res == nil || res.StatusCode != 200 {
				t.Fatalf("call 2: res=%v err=%v", res, err)
			}
			res.Body.Close()
			if len(sent) != 2 || sent[1] != "zstd" {
				t.Fatalf("call 2 sent %q, want zstd after clearing all stale dicts", sent)
			}

			// Call 3: re-kept body4 lets dcz resume immediately.
			res, err = s.forwardOnce(t.Context(), p, provider.Responses, "/responses", body4, http.Header{})
			if err != nil || res == nil || res.StatusCode != 200 {
				t.Fatalf("call 3: res=%v err=%v", res, err)
			}
			res.Body.Close()
			if len(sent) != 3 || sent[2] != "dcz" {
				t.Fatalf("call 3 sent %q, want dcz", sent)
			}
		})
	}

	t.Run("keeps_concurrent_newer_and_ignores_non_empty_502_or_cancel", func(t *testing.T) {
		freshDicts(t)
		route := prevRoute(p)
		sentDicts.put(route, &sentDict{sum: sha256.Sum256(body1), body: body1, at: anchorsOf(body1), when: time.Now()})
		sentDicts.put("other", &sentDict{sum: sha256.Sum256(body1), body: body1, at: anchorsOf(body1), when: time.Now()})

		// 1. Non-empty 502 (real upstream error): body intact, dicts untouched.
		req := httptest.NewRequest("POST", "/responses", nil)
		d, _ := sendDict(p, req, body3)
		if d == nil || d.enc != "dcz" {
			t.Fatalf("want dcz, got %+v", d)
		}
		errJSON := `{"error":{"message":"upstream temporarily unavailable"}}`
		res, err := d.after(req, &http.Response{StatusCode: http.StatusBadGateway, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(errJSON))}, nil, nil)
		if err != nil || res == nil || res.StatusCode != http.StatusBadGateway {
			t.Fatalf("non-empty 502: res=%v err=%v", res, err)
		}
		gotBody, _ := io.ReadAll(res.Body)
		res.Body.Close()
		if string(gotBody) != errJSON {
			t.Fatalf("non-empty 502 body=%q, want %q", gotBody, errJSON)
		}
		if len(sentDicts.routes[route]) != 1 {
			t.Fatalf("non-empty 502 dropped dicts: %d", len(sentDicts.routes[route]))
		}

		// 2. Context canceled during reset or unrelated ECONNREFUSED: dicts untouched.
		cctx, cancel := context.WithCancel(t.Context())
		reqC := httptest.NewRequestWithContext(cctx, "POST", "/responses", nil)
		dC, _ := sendDict(p, reqC, body3)
		cancel()
		dC.after(reqC, nil, syscall.ECONNRESET, nil)
		if len(sentDicts.routes[route]) != 1 {
			t.Fatalf("canceled reset dropped dicts: %d", len(sentDicts.routes[route]))
		}
		reqR := httptest.NewRequest("POST", "/responses", nil)
		dR, _ := sendDict(p, reqR, body3)
		dR.after(reqR, nil, syscall.ECONNREFUSED, nil)
		if len(sentDicts.routes[route]) != 1 {
			t.Fatalf("ECONNREFUSED dropped dicts: %d", len(sentDicts.routes[route]))
		}

		// 3. Concurrent confirmation of a newer dictionary (and even re-confirmation
		// of body1) after d started must survive when d later resets.
		reqConc := httptest.NewRequest("POST", "/responses", nil)
		dConc, _ := sendDict(p, reqConc, body3)
		sentDicts.put(route, &sentDict{sum: sha256.Sum256(body2), body: body2, at: anchorsOf(body2), when: time.Now()})
		dConc.after(reqConc, nil, syscall.ECONNRESET, nil)
		if len(sentDicts.routes[route]) != 1 || sentDicts.routes[route][0].sum != sha256.Sum256(body2) {
			t.Fatalf("concurrent newer dict lost or stale kept: %d", len(sentDicts.routes[route]))
		}
		if len(sentDicts.routes["other"]) != 1 {
			t.Fatalf("other route affected: %d", len(sentDicts.routes["other"]))
		}
	})
}

// A magpie from before this never says it keeps a body: it is sent every
// one as it was, uncompressed, as before.
func TestRemoteMagpieFromBeforeIsSentBodiesAsTheyWere(t *testing.T) {
	freshRemoteTurns(t)
	freshDicts(t)
	hop := &hopLog{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hop.add(r)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	if err := provider.Save(provider.Provider{ID: "office", Name: "Office", Preset: provider.RemoteMagpiePreset, Key: "rk", Models: []string{"fake/m1"}, Anthropic: srv.URL}); err != nil {
		t.Fatal(err)
	}
	h := New().Handler()
	c := newAgentChat(t, 9)
	for i := range 3 {
		body := c.turn(i)
		if rec := askMessages(t, h, body); rec.Code != 200 {
			t.Fatalf("turn %d: %d %s", i, rec.Code, rec.Body.String())
		}
		if ce := hop.header(i).Get("Content-Encoding"); ce != "" || !json.Valid(hop.wire(i)) {
			t.Fatalf("turn %d went %q", i, ce)
		}
	}
}

// keptRequest is a magpie's request to h, from addr with key id.
func keptRequest(body []byte, key, addr string, header map[string]string) *http.Request {
	r := httptest.NewRequest("POST", "/v1/messages", bytes.NewReader(body))
	r.RemoteAddr = addr
	r.Header.Set("User-Agent", "magpie/0.1.9999")
	for k, v := range header {
		r.Header.Set(k, v)
	}
	return r.WithContext(access.WithIdentity(r.Context(), access.Identity{KeyID: key}))
}

// A body kept for one caller is no other's: another key, or the same key
// from another computer, naming it is answered as a dictionary not held,
// and nothing is decoded against it. A body that doesn't decode, or
// decodes to another than the digest names, goes no further either.
func TestKeptBodyIsOnlyItsCallers(t *testing.T) {
	freshDicts(t)
	reached := 0
	var got []byte
	h := keptBodyRequests(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reached++
		got, _ = io.ReadAll(r.Body)
		if r.Header.Get(availableDictHeader) != "" || r.Header.Get(KeepBodyHeader) != "" || r.Header.Get("Content-Encoding") != "" {
			t.Errorf("passed on with %v", r.Header)
		}
	}))
	c := newAgentChat(t, 3)
	first := c.turn(0)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, keptRequest(first, "keyA", "10.0.0.2:1", map[string]string{KeepBodyHeader: "dcz"}))
	sum := sha256.Sum256(first)
	if rec.Header().Get(KeptBodyHeader) != sfBinary(sum) || reached != 1 {
		t.Fatalf("not kept: %v", rec.Header())
	}
	next := c.turn(1)
	z, err := dczEncode(next, first, anchorsOf(first))
	if err != nil {
		t.Fatal(err)
	}
	dz := map[string]string{"Content-Encoding": "dcz", availableDictHeader: sfBinary(sum), BodyDigestHeader: sfBinary(sha256.Sum256(next))}
	for _, tc := range []struct {
		name, key, addr string
		body            []byte
		header          map[string]string
	}{
		{"another key", "keyB", "10.0.0.2:1", z, dz},
		{"no key", "", "10.0.0.2:1", z, dz},
		{"another computer", "keyA", "10.0.0.3:1", z, dz},
		{"a corrupt body", "keyA", "10.0.0.2:1", append(slices.Clone(z[:len(z)/2]), 0xff, 0xff, 0xff), dz},
		{"a flipped byte", "keyA", "10.0.0.2:1", flipped(t, z, first, next), dz},
		{"another digest", "keyA", "10.0.0.2:1", z, map[string]string{"Content-Encoding": "dcz", availableDictHeader: sfBinary(sum), BodyDigestHeader: sfBinary(sha256.Sum256(first))}},
		{"no digest", "keyA", "10.0.0.2:1", z, map[string]string{"Content-Encoding": "dcz", availableDictHeader: sfBinary(sum)}},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, keptRequest(tc.body, tc.key, tc.addr, tc.header))
		if rec.Code != 400 || rec.Header().Get(DictMissHeader) == "" || reached != 1 {
			t.Fatalf("%s: %d %v, reached %d", tc.name, rec.Code, rec.Header(), reached)
		}
	}
	// its own caller's is decoded, as it was sent
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, keptRequest(z, "keyA", "10.0.0.2:9", dz))
	if rec.Code != 200 || reached != 2 || !bytes.Equal(got, next) {
		t.Fatalf("own caller: %d, reached %d, %d bytes", rec.Code, reached, len(got))
	}
	// a client that isn't a magpie gets nothing kept, and a "dcz" body is
	// one it can't send
	rec = httptest.NewRecorder()
	r := keptRequest(first, "keyA", "10.0.0.2:1", map[string]string{KeepBodyHeader: "dcz"})
	r.Header.Set("User-Agent", "curl/8")
	h.ServeHTTP(rec, r)
	if rec.Header().Get(KeptBodyHeader) != "" {
		t.Fatalf("kept a plain client's body")
	}
}

// flipped is z with one byte from its middle on flipped where the flip
// changes what it decodes to: a bit zstd doesn't read (a table entry no
// symbol uses) decodes to the same body, which is rightly passed on, so
// which byte that is depends on the package's sources newAgentChat reads.
func flipped(t *testing.T, z, dict, want []byte) []byte {
	t.Helper()
	for i := len(z) / 2; i < len(z); i++ {
		b := slices.Clone(z)
		b[i] ^= 0x40
		r, err := dczReader(bytes.NewReader(b), dict)
		if err != nil {
			return b
		}
		got, err := io.ReadAll(r)
		r.Close()
		if err != nil || !bytes.Equal(got, want) {
			return b
		}
	}
	t.Fatal("no byte past the middle changes the body")
	return nil
}

// A magpie keeps no more than dictPerScope bodies of a caller, nor more
// than its bounds in bytes, the least lately used going first.
func TestKeptBodiesBounded(t *testing.T) {
	k := newKeptBodies()
	body := func(i, n int) []byte { return bytes.Repeat([]byte{byte(i)}, n) }
	for i := range dictPerScope + 3 {
		k.put("a", body(i, 1000))
	}
	if n := len(k.scopes["a"]); n != dictPerScope {
		t.Fatalf("%d kept", n)
	}
	if k.get("a", sha256.Sum256(body(0, 1000))) != nil || k.get("a", sha256.Sum256(body(dictPerScope+2, 1000))) == nil {
		t.Fatal("the oldest kept, or the newest not")
	}
	for i := range 4 {
		k.put("b", body(i, dictScopeBytes/3))
	}
	if k.size > dictServerBytes || len(k.scopes["b"]) > 3 {
		t.Fatalf("%d bytes, %d of b's", k.size, len(k.scopes["b"]))
	}
	for i := range 20 {
		k.put(fmt.Sprintf("c%d", i), body(i, dictScopeBytes/4))
	}
	if k.size > dictServerBytes {
		t.Fatalf("%d bytes kept", k.size)
	}
	// and gone after dictTTL
	now := time.Now()
	k.now = func() time.Time { return now.Add(dictTTL + time.Minute) }
	if k.get("a", sha256.Sum256(body(dictPerScope+2, 1000))) != nil {
		t.Fatal("kept past its time")
	}
	// this side's too
	s := newSentBodies()
	for i := range 40 {
		b := body(i, dictClientBytes/8)
		s.put(fmt.Sprintf("r%d", i%5), &sentDict{sum: sha256.Sum256(b), body: b, when: time.Now().Add(time.Duration(i) * time.Second)})
	}
	if s.size > dictClientBytes {
		t.Fatalf("this side kept %d bytes", s.size)
	}
}

// imageHistory is a request whose history holds images, as base64, and the
// user's words after them, as recih's fixtures in #7866 have it.
func imageHistory(images [][]byte, words ...string) []byte {
	blocks := []any{}
	for _, b := range images {
		blocks = append(blocks, map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": base64.StdEncoding.EncodeToString(b)}})
	}
	msgs := []any{map[string]any{"role": "user", "content": blocks}}
	for _, w := range words {
		msgs = append(msgs, map[string]any{"role": "user", "content": w})
	}
	b, _ := json.Marshal(map[string]any{"model": "office/fake/m1", "max_tokens": 32000, "system": "You are an agent.", "messages": msgs})
	return b
}

// randomImages are n images of size bytes in all, as random as a PNG or
// JPEG is to a compressor.
func randomImages(seed uint64, size, n int) [][]byte {
	r := rand.New(rand.NewPCG(seed, seed^0x9e37))
	out := make([][]byte, n)
	for i := range out {
		out[i] = make([]byte, size/n)
		for j := 0; j < len(out[i]); j += 8 {
			v := r.Uint64()
			for k := 0; k < 8 && j+k < len(out[i]); k++ {
				out[i][j+k] = byte(v >> (8 * k))
			}
		}
	}
	return out
}

// A history of images several MB long, sent again unchanged with a word
// added, goes as a few KB, as a short one does: zstd's own finder reached
// only the dictionary's end, so 6 MiB of images went as 89% of the body
// and 12 MiB as 96% (recih, #7866). Images added, replaced or reordered
// go as what is new, no more than its base64; all new, as plain zstd
// would have them.
func TestDictReachesALongImageHistory(t *testing.T) {
	p := provider.Provider{ID: "office", Preset: provider.RemoteMagpiePreset, Key: "rk", Chat: "http://office:3425/v1"}
	b64 := func(ims ...[]byte) int {
		n := 0
		for _, b := range ims {
			n += base64.StdEncoding.EncodedLen(len(b))
		}
		return n
	}
	six := randomImages(10, 6<<20, 4)
	fresh := randomImages(99, 6<<20, 4)
	type tc struct {
		name       string
		dict, body []byte
		most       int // bytes it may go as
	}
	var cases []tc
	for _, mb := range []int{1, 3, 6, 12} {
		ims := randomImages(uint64(mb), mb<<20, 4)
		cases = append(cases, tc{fmt.Sprintf("%d MiB unchanged", mb), imageHistory(ims, "look"), imageHistory(ims, "look", "continue"), 8 << 10})
	}
	cases = append(cases,
		tc{"reordered", imageHistory(six, "look"), imageHistory([][]byte{six[3], six[1], six[0], six[2]}, "look", "continue"), 8 << 10},
		tc{"one added", imageHistory(six, "look"), imageHistory(append(slices.Clone(six), fresh[0]), "look", "continue"), b64(fresh[0]) + 8<<10},
		tc{"one replaced", imageHistory(six, "look"), imageHistory([][]byte{six[0], fresh[1], six[2], six[3]}, "look", "continue"), b64(fresh[1]) + 8<<10},
		tc{"all new", imageHistory(six, "look"), imageHistory(fresh, "look", "continue"), 0},
	)
	for _, c := range cases {
		freshDicts(t)
		route := prevRoute(p)
		sentDicts.put(route, &sentDict{sum: sha256.Sum256(c.dict), body: c.dict, at: anchorsOf(c.dict), when: time.Now()})
		req := httptest.NewRequest("POST", "http://office:3425/v1/messages", nil)
		start := time.Now()
		d, sent := sendDict(p, req, c.body)
		took := time.Since(start)
		if d == nil {
			t.Fatalf("%s: no dictSend", c.name)
		}
		wire := c.body
		if d.enc != "" {
			wire, _ = io.ReadAll(req.Body)
		}
		if len(wire) != sent {
			t.Fatalf("%s: %d bytes on the wire, %d said", c.name, len(wire), sent)
		}
		most := c.most
		if most == 0 {
			most = len(zstdEncode(c.body)) + 1<<10
		}
		t.Logf("%s: %d bytes as %q %d (%.3f%%), plain zstd %d, in %v", c.name, len(c.body), d.enc, sent, 100*float64(sent)/float64(len(c.body)),
			len(zstdEncode(c.body)), took.Round(time.Millisecond))
		if d.enc == "dcz" {
			rd, err := dczReader(bytes.NewReader(wire), c.dict)
			if err != nil {
				t.Fatal(err)
			}
			got, err := io.ReadAll(rd)
			rd.Close()
			if err != nil || !bytes.Equal(got, c.body) {
				t.Fatalf("%s decoded %d bytes of %d, %v", c.name, len(got), len(c.body), err)
			}
		} else if c.most != 0 {
			t.Fatalf("%s went %q", c.name, d.enc)
		}
		if sent > most {
			t.Fatalf("%s went as %d bytes, more than %d", c.name, sent, most)
		}
	}
}

// A frame that copies from the dictionary decodes to what it copies, at
// any length a block split can leave, from anywhere in the dictionary,
// and after another frame.
func TestCopyFrameDecodes(t *testing.T) {
	dict := randomImages(7, 3<<20, 1)[0]
	sum := sha256.Sum256(dict)
	window := dictWindow(len(dict))
	for _, n := range []int{dczRunMin, zstdBlockMax - 1, zstdBlockMax, zstdBlockMax + 1, zstdBlockMax + 2, zstdBlockMax + 3, 2*zstdBlockMax + 1, len(dict)} {
		for _, from := range []int{0, 12345, len(dict) - n} {
			if from+n > len(dict) {
				continue
			}
			z := append(append([]byte{}, dczMagic...), sum[:]...)
			z = appendCopyFrame(z, len(dict)-from, n, window)
			z = appendCopyFrame(z, len(dict), 100, window) // the dictionary's start, after
			rd, err := dczReader(bytes.NewReader(z), dict)
			if err != nil {
				t.Fatal(err)
			}
			got, err := io.ReadAll(rd)
			rd.Close()
			want := append(slices.Clone(dict[from:from+n]), dict[:100]...)
			if err != nil || !bytes.Equal(got, want) {
				t.Fatalf("%d bytes from %d: decoded %d, %v", n, from, len(got), err)
			}
		}
	}
}
