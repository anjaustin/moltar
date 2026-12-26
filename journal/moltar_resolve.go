// Standalone model for the determinism experiment. No Moltar runtime dependency.
// stdin: v1 DIGEST SUBJECT RELATION SCOPE UNIT<TAB>RECORD<TAB>RECORD...
// RECORD: ID SUBJECT RELATION SCOPE UNIT VALUE REPLACES_ID (0 for a new report).
// The caller supplies the trusted snapshot digest independently of the records.
package main

import (
	"bufio"
	"crypto/sha256"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

const version = "v1"

type key [4]string
type fact struct {
	key
	value    string
	replaces int
}

var units = map[string]string{
	"temperature": "degc", "duration": "min", "mass": "g",
	"length": "m", "price": "usd_cents", "count": "each",
}

func name(s string, query bool) bool {
	if s == "?" && query {
		return true
	}
	if len(s) == 0 || len(s) > 32 || s[0] < 'a' || s[0] > 'z' {
		return false
	}
	for _, c := range s {
		if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_') {
			return false
		}
	}
	return true
}

func (k key) valid(query bool) bool {
	return name(k[0], query) && name(k[2], query) && k[3] != "" && units[k[1]] == k[3]
}

func integer(s string) (int, bool) {
	n, err := strconv.ParseInt(s, 10, 32)
	return int(n), err == nil && strconv.FormatInt(n, 10) == s
}

func resolve(input string) string {
	fields := strings.Split(input, "\t")
	header, records := fields[0], fields[1:]
	q := strings.Split(header, " ")
	if len(q) != 6 || q[0] != version || len(records) > 4096 {
		return "ERROR"
	}
	ask := key{q[2], q[3], q[4], q[5]}
	if !ask.valid(true) {
		return "ERROR"
	}

	// Sort for stable snapshot identity. Physical order never means recency.
	sort.Strings(records)
	h := sha256.New()
	fmt.Fprintln(h, version)
	facts := make(map[int]fact, len(records))
	for _, row := range records {
		fmt.Fprintln(h, row)
		f := strings.Split(row, " ")
		if len(f) != 7 {
			return "ERROR"
		}
		k := key{f[1], f[2], f[3], f[4]}
		id, idOK := integer(f[0])
		v, valueOK := integer(f[5])
		parent, parentOK := integer(f[6])
		_, duplicate := facts[id]
		if !idOK || duplicate || !k.valid(false) || !valueOK || v < 0 && k[1] != "temperature" ||
			!parentOK || parent < 0 || parent >= id {
			return "ERROR"
		}
		facts[id] = fact{k, f[5], parent}
	}
	if fmt.Sprintf("%x", h.Sum(nil)) != q[1] {
		return "ERROR"
	}
	retired := make(map[int]bool)
	for _, f := range facts {
		if f.replaces != 0 {
			target, ok := facts[f.replaces]
			if !ok || target.key != f.key {
				return "ERROR"
			}
			retired[f.replaces] = true
		}
	}
	if ask[0] == "?" || ask[2] == "?" {
		return header + " CLARIFY - -"
	}
	var ids []int
	for id, f := range facts {
		if !retired[id] && f.key == ask {
			ids = append(ids, id)
		}
	}
	if len(ids) == 0 {
		return header + " UNKNOWN - -"
	}
	sort.Ints(ids)
	status, value := "ANSWER", facts[ids[0]].value
	var cites []string
	for _, id := range ids {
		cites = append(cites, strconv.Itoa(id))
		if facts[id].value != value {
			status, value = "CONFLICT", "-"
		}
	}
	return header + " " + status + " " + value + " " + strings.Join(cites, ",")
}

func main() {
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(nil, 1<<20)
	out := bufio.NewWriter(os.Stdout)
	for in.Scan() {
		fmt.Fprintln(out, resolve(in.Text()))
	}
	if out.Flush() != nil || in.Err() != nil {
		os.Exit(1)
	}
}
