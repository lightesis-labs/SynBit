/// Hai lô dùng chung bảng chỉ đọc và mã đã dịch. Mỗi lô có hàng đợi,
/// vùng nhớ ghim, tham số, kết quả, trạng thái lỗi và vùng tạm riêng.
pub struct BatchPipeline {
    kernel: Kernel,
    reduce: Option<Handle>,
    lanes: Vec<Lane>,
    fields: usize,
    capacity: usize,
    max_threads: usize,
    table_len: u32,
}

struct Lane {
    stream: Handle,
    host: *mut u32,
    arrays: Vec<u64>,
    args: Arguments,
    rows: usize,
}

impl Drop for BatchPipeline {
    fn drop(&mut self) {
        let d = &self.kernel.driver;
        for lane in &self.lanes {
            unsafe {
                // Kể cả khi việc đưa lô vào hàng đợi lỗi giữa chừng.
                (d.stream_sync)(lane.stream);
                (d.host_free)(lane.host.cast());
            }
        }
        // Kernel huỷ ngữ cảnh cùng các hàng đợi và vùng nhớ trên card.
    }
}

impl BatchPipeline {
    pub fn open(
        program: &Program, reduce: Option<&Program>, table: &[u32], fields: usize,
        capacity: usize, max_threads: usize, device: i32, depth: usize,
    ) -> Result<Self> {
        verify(program)?;
        let count = program.arrays.len();
        if !(1..=2).contains(&depth) || fields == 0 || fields >= count
            || capacity == 0 || capacity > max_threads
            || program.scalars.len() != usize::from(reduce.is_some())
            || (reduce.is_none() && count != fields + 1)
        {
            return Err("invalid batch pipeline shape".into());
        }
        for p in std::iter::once(program).chain(reduce) {
            verify(p)?;
            if p.arrays != program.arrays || p.scalars != program.scalars {
                return Err("incompatible reduction".into());
            }
            for &word in &p.code {
                let (op, _, array, _) = crate::unpack(word);
                if matches!(op, 38 | 42..=44) && array == 0 {
                    return Err("batch table must be read-only".into());
                }
            }
        }
        let table_len = array_len(table.len())?;
        array_len(max_threads)?;
        let host_bytes = capacity.checked_mul(fields + 1)
            .and_then(|n| n.checked_add(count + 3))
            .and_then(|n| n.checked_mul(4))
            .ok_or("batch buffer too large")?;
        if max_threads > isize::MAX as usize / 4 || host_bytes > isize::MAX as usize {
            return Err("batch exceeds address space".into());
        }
        unsafe {
            let kernel = Kernel::open(program, device)?;
            let reduce = reduce.map(|p| kernel.load(p).map(|pair| pair.1)).transpose()?;
            let mut pipe = Self {
                kernel, reduce, fields, capacity, max_threads, table_len,
                lanes: Vec::with_capacity(depth),
            };
            let d = &pipe.kernel.driver;
            let shared = d.alloc(table)?;
            for _ in 0..depth {
                let mut arrays = vec![shared];
                for index in 1..count {
                    let len = if index <= fields { capacity } else { max_threads };
                    arrays.push(d.alloc_empty(len * 4)?);
                }
                let args = Arguments {
                    out: d.alloc_empty(max_threads * 4)?,
                    status: d.alloc_empty(8)?,
                    table: d.alloc(&arrays)?,
                    lengths: d.alloc_empty(count * 4)?,
                    scalars: d.alloc_empty(4)?,
                };
                let mut stream = std::ptr::null_mut();
                let mut host = std::ptr::null_mut();
                d.check((d.stream_create)(&mut stream, 1))?;
                d.check((d.host_alloc)(&mut host, host_bytes, 0))?;
                pipe.lanes.push(Lane { stream, host: host.cast(), arrays, args, rows: 0 });
            }
            // Hai hàng đợi không tự đợi việc nạp bảng trên hàng mặc định.
            d.check((d.cu_ctx_synchronize)())?;
            Ok(pipe)
        }
    }

    /// Nhận dữ liệu theo hàng. Chỉ đọc kết quả sau finish trên đúng hàng đợi.
    pub fn submit(&mut self, slot: usize, words: &[u32], parts: usize) -> Result<()> {
        let lane = self.lanes.get_mut(slot).ok_or("invalid slot")?;
        let rows = words.len() / self.fields;
        if lane.rows != 0 || rows == 0 || rows > self.capacity || rows * self.fields != words.len()
            || parts == 0 || parts > self.max_threads / rows || (self.reduce.is_none() && parts != 1)
        {
            return Err("invalid batch or slot busy".into());
        }
        let d = &self.kernel.driver;
        let s = lane.stream;
        let count = lane.arrays.len();
        // Từ đầu khối ghim: hai mã lỗi, độ dài các mảng, parts, các cột, kết quả.
        // Mọi chỉ số bị chặn bởi capacity, fields và max_threads lúc mở.
        unsafe {
            let meta = lane.host.add(2);
            *meta = self.table_len;
            *meta.add(count) = parts as u32;
            for j in 1..count {
                *meta.add(j) = if j <= self.fields { rows } else { self.max_threads } as u32;
            }
            let data = meta.add(count + 1);
            let input = std::slice::from_raw_parts_mut(data, words.len());
            if self.fields == 1 {
                input.copy_from_slice(words);
            } else {
                for (r, row) in words.chunks_exact(self.fields).enumerate() {
                    for (j, &x) in row.iter().enumerate() {
                        input[j * rows + r] = x;
                    }
                }
            }
            // Nếu trình điều khiển lỗi giữa chừng, khoá vùng này đến khi đóng.
            lane.rows = usize::MAX;
            let args = &mut lane.args;
            d.check((d.zero_async)(args.status, 0, 8, s))?;
            d.check((d.upload_async)(args.lengths, meta.cast(), count * 4, s))?;
            for j in 0..self.fields {
                d.check((d.upload_async)(lane.arrays[j + 1], data.add(j * rows).cast(), rows * 4, s))?;
            }
            if self.reduce.is_some() {
                d.check((d.upload_async)(args.scalars, meta.add(count).cast(), 4, s))?;
                for &ptr in &lane.arrays[self.fields + 1..] {
                    d.check((d.zero_async)(ptr, 0, self.max_threads * 4, s))?;
                }
            }
            self.kernel.enqueue(self.kernel.function, args, (rows * parts) as u32, s, false)?;
            if let Some(reduce) = self.reduce {
                // Giữ lỗi của lượt đầu kể cả khi lượt sau cũng lỗi.
                let second = Arguments { status: args.status + 4, ..*args };
                self.kernel.enqueue(reduce, &second, rows as u32, s, false)?;
            }
            d.check((d.download_async)(lane.host.cast(), args.status, 8, s))?;
            d.check((d.download_async)(data.add(words.len()).cast(), args.out, rows * 4, s))?;
            lane.rows = rows;
        }
        Ok(())
    }

    pub fn finish(&mut self, slot: usize) -> Result<Vec<u32>> {
        let lane = self.lanes.get_mut(slot).ok_or("invalid slot")?;
        if lane.rows == 0 || lane.rows == usize::MAX {
            return Err("no pending batch".into());
        }
        let d = &self.kernel.driver;
        unsafe {
            d.check((d.stream_sync)(lane.stream))?;
            let rows = std::mem::take(&mut lane.rows);
            for fault in [*lane.host, *lane.host.add(1)] {
                match fault {
                    0 => (),
                    1 => return Err("index out of bounds".into()),
                    2 => return Err("loop budget exhausted".into()),
                    v => return Err(format!("GPU fault {v}")),
                }
            }
            let out = lane.host.add(3 + lane.arrays.len() + rows * self.fields);
            Ok(std::slice::from_raw_parts(out, rows).to_vec())
        }
    }
}
