def lookup(i: index, table: i32s, q: i32s) -> i32:
    return table[q[i] % len(table)]
