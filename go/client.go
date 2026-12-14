// Package synbit is a client for synbit-server: single queries, whole-array
// batches over the binary wire format, and Submit, which coalesces the values of
// many goroutines into one batch request.
//
// The wire carries 32-bit words, little endian. Which type they are (i32, u32 or
// f32) is fixed by the kernel the server runs; Health reports it, and the Int32 and
// Float32 helpers convert from and to the words.
package synbit

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// ServerError is a non-2xx answer from synbit-server.
type ServerError struct {
	Status  int
	Message string
}

func (e *ServerError) Error() string {
	return fmt.Sprintf("synbit-server HTTP %d: %s", e.Status, e.Message)
}

// ErrClosed is returned by calls made after Close.
var ErrClosed = errors.New("synbit: client is closed")

// Health is the body of GET /healthz.
type Health struct {
	Status       string `json:"status"`
	Ready        bool   `json:"ready"`
	ShuttingDown bool   `json:"shutting_down"`
	Backend      string `json:"backend"`
	Argument     string `json:"argument"`
	Returns      string `json:"returns"`
	MaxBatch     int    `json:"max_batch"`
	InFlight     int    `json:"in_flight"`
}

// Options tune a Client. The zero value is usable.
type Options struct {
	// MaxConns bounds the connections to the server (default 64).
	MaxConns int
	// BatchMaxSize is the most values Submit puts into one request (default 4096).
	BatchMaxSize int
	// BatchMaxWait is how long Submit waits for company before it sends. Zero sends
	// whatever the other goroutines have queued by then, without sleeping.
	BatchMaxWait time.Duration
	// Timeout covers one whole request (default 30 s); a negative value disables it.
	Timeout time.Duration
}

type pending struct {
	value uint32
	done  chan result
}

type result struct {
	word uint32
	err  error
}

// Client is safe for concurrent use.
type Client struct {
	base    string
	http    *http.Client
	options Options

	queue   chan pending
	closing chan struct{}
	loops   sync.WaitGroup // the collector and every batch still on its way

	mu      sync.Mutex // guards started and closed, so Add never races Wait
	started bool
	closed  bool
}

// New connects lazily to the server at rawURL (http://host:port).
func New(rawURL string, options Options) (*Client, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, err
	}
	if parsed.Scheme != "http" || parsed.Host == "" {
		return nil, fmt.Errorf("synbit: expected an http:// URL, got %q", rawURL)
	}
	if options.MaxConns <= 0 {
		options.MaxConns = 64
	}
	if options.BatchMaxSize <= 0 {
		options.BatchMaxSize = 4096
	}
	if options.Timeout == 0 {
		options.Timeout = 30 * time.Second
	}
	transport := &http.Transport{
		MaxIdleConns:        options.MaxConns,
		MaxIdleConnsPerHost: options.MaxConns,
		MaxConnsPerHost:     options.MaxConns,
		IdleConnTimeout:     90 * time.Second,
	}
	timeout := options.Timeout
	if timeout < 0 {
		timeout = 0
	}
	return &Client{
		base:    strings.TrimRight(parsed.String(), "/"),
		http:    &http.Client{Transport: transport, Timeout: timeout},
		options: options,
		queue:   make(chan pending),
		closing: make(chan struct{}),
	}, nil
}

func (c *Client) do(ctx context.Context, method, path string, body []byte, contentType string) ([]byte, error) {
	select {
	case <-c.closing:
		return nil, ErrClosed
	default:
	}
	var reader io.Reader
	if body != nil {
		reader = bytes.NewReader(body) // lets the transport replay it on a connection the server closed
	}
	request, err := http.NewRequestWithContext(ctx, method, c.base+path, reader)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		request.Header.Set("Content-Type", contentType)
	}
	if body != nil {
		// A batch is a pure computation, so it may be sent again. net/http only replays a
		// POST on a connection the server closed when the request carries this key (the
		// nil value keeps the header off the wire).
		request.Header["Idempotency-Key"] = nil
	}
	response, err := c.http.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, err
	}
	if response.StatusCode >= 400 {
		return nil, &ServerError{Status: response.StatusCode, Message: string(data)}
	}
	return data, nil
}

// Health asks the server whether it is ready and which types its kernel uses.
func (c *Client) Health(ctx context.Context) (Health, error) {
	var health Health
	data, err := c.do(ctx, http.MethodGet, "/healthz", nil, "")
	if err != nil {
		return health, err
	}
	return health, json.Unmarshal(data, &health)
}

// Stats returns the server's runtime counters.
func (c *Client) Stats(ctx context.Context) (map[string]any, error) {
	data, err := c.do(ctx, http.MethodGet, "/stats", nil, "")
	if err != nil {
		return nil, err
	}
	var stats map[string]any
	return stats, json.Unmarshal(data, &stats)
}

// Query sends one value (its decimal text) and returns the server's answer text.
func (c *Client) Query(ctx context.Context, value string) (string, error) {
	data, err := c.do(ctx, http.MethodGet, "/?q="+url.QueryEscape(value), nil, "")
	return string(data), err
}

// Batch sends the words as one request and returns one answer word per value.
func (c *Client) Batch(ctx context.Context, words []uint32) ([]uint32, error) {
	if len(words) == 0 {
		return nil, errors.New("synbit: batch must not be empty")
	}
	body := make([]byte, 4*len(words))
	for i, word := range words {
		binary.LittleEndian.PutUint32(body[4*i:], word)
	}
	data, err := c.do(ctx, http.MethodPost, "/batch", body, "application/octet-stream")
	if err != nil {
		return nil, err
	}
	if len(data) != len(body) {
		return nil, fmt.Errorf("synbit: server returned %d bytes for %d values", len(data), len(words))
	}
	answers := make([]uint32, len(words))
	for i := range answers {
		answers[i] = binary.LittleEndian.Uint32(data[4*i:])
	}
	return answers, nil
}

// BatchInt32 is Batch for a kernel that takes and returns i32.
func (c *Client) BatchInt32(ctx context.Context, values []int32) ([]int32, error) {
	words := make([]uint32, len(values))
	for i, v := range values {
		words[i] = uint32(v)
	}
	answers, err := c.Batch(ctx, words)
	out := make([]int32, len(answers))
	for i, w := range answers {
		out[i] = int32(w)
	}
	return out, err
}

// BatchFloat32 is Batch for a kernel that takes and returns f32.
func (c *Client) BatchFloat32(ctx context.Context, values []float32) ([]float32, error) {
	words := make([]uint32, len(values))
	for i, v := range values {
		words[i] = math.Float32bits(v)
	}
	answers, err := c.Batch(ctx, words)
	out := make([]float32, len(answers))
	for i, w := range answers {
		out[i] = math.Float32frombits(w)
	}
	return out, err
}

// Submit queues one value and returns its answer. Values that goroutines submit at
// about the same time travel in one request, so the server runs them as one batch.
// If ctx ends first, Submit returns ctx.Err(); the value may still be computed.
func (c *Client) Submit(ctx context.Context, word uint32) (uint32, error) {
	if err := c.startCollector(); err != nil {
		return 0, err
	}
	item := pending{value: word, done: make(chan result, 1)}
	select {
	case c.queue <- item:
	case <-c.closing:
		return 0, ErrClosed
	case <-ctx.Done():
		return 0, ctx.Err()
	}
	select {
	case outcome := <-item.done:
		return outcome.word, outcome.err
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}

// SubmitInt32 is Submit for a kernel that takes and returns i32.
func (c *Client) SubmitInt32(ctx context.Context, value int32) (int32, error) {
	word, err := c.Submit(ctx, uint32(value))
	return int32(word), err
}

func (c *Client) startCollector() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrClosed
	}
	if !c.started {
		c.started = true
		c.loops.Add(1)
		go c.collect()
	}
	return nil
}

// collect gathers queued values into groups and sends each group on its own goroutine.
func (c *Client) collect() {
	defer c.loops.Done()
	for {
		var first pending
		select {
		case first = <-c.queue:
		case <-c.closing:
			return
		}
		group := []pending{first}
		var deadline <-chan time.Time
		var timer *time.Timer
		if c.options.BatchMaxWait > 0 {
			timer = time.NewTimer(c.options.BatchMaxWait)
			deadline = timer.C
		}
	fill:
		for len(group) < c.options.BatchMaxSize {
			if deadline == nil {
				select {
				case item := <-c.queue:
					group = append(group, item)
				default:
					break fill
				}
				continue
			}
			select {
			case item := <-c.queue:
				group = append(group, item)
			case <-deadline:
				break fill
			case <-c.closing:
				break fill
			}
		}
		if timer != nil {
			timer.Stop()
		}
		c.loops.Add(1)
		go c.send(group)
	}
}

func (c *Client) send(group []pending) {
	defer c.loops.Done()
	words := make([]uint32, len(group))
	for i, item := range group {
		words[i] = item.value
	}
	answers, err := c.Batch(context.Background(), words)
	for i, item := range group {
		if err != nil {
			item.done <- result{err: err}
		} else {
			item.done <- result{word: answers[i]}
		}
	}
}

// Close stops the batcher, fails the calls still waiting and drops idle connections.
func (c *Client) Close() {
	c.mu.Lock()
	already := c.closed
	c.closed = true
	c.mu.Unlock()
	if already {
		return
	}
	close(c.closing)
	c.loops.Wait()
	c.http.CloseIdleConnections()
}
