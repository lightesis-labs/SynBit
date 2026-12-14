/// Hai lô dùng chung bảng chỉ đọc và mã đã dịch. Mỗi lô có hàng đợi,
/// vùng nhớ ghim, tham số, kết quả, trạng thái lỗi và vùng tạm riêng.
/// Các chương trình nối (`then`) nhận đáp án của bước trước ngay trên card.
pub struct BatchPipeline {
    kernel: Kernel,
    reduce: Option<Handle>,
    /// Entry point of each chained program, and whether it reads the table.
    then: Vec<(Handle, bool)>,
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
    /// Arguments of each chained program; its input is the step before's `out`.
    then: Vec<Arguments>,
    rows: usize,
}

impl Lane {
    /// Status words at the start of the pinned block: main, reduce, each stage.
    fn faults(&self) -> usize {
        2 + self.then.len()
    }
    /// Words before the request columns: faults, lengths of the main arrays,
    /// parts, and two lengths for each stage.
    fn header(&self) -> usize {
        self.faults() + self.arrays.len() + 1 + 2 * self.then.len()
    }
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
        program: &Program, reduce: Option<&Program>, then: &[Program], table: &[u32],
        fields: usize, capacity: usize, max_threads: usize, device: i32, depth: usize,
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
            if writes_first_array(p) {
                return Err("batch table must be read-only".into());
            }
        }
        let answers = reduce.unwrap_or(program);
        check_chain(&program.arrays[0], &answers.returns, then)?;
        let table_len = array_len(table.len())?;
        array_len(max_threads)?;
        let host_bytes = capacity.checked_mul(fields + 1)
            .and_then(|n| n.checked_add(count + 3 + 3 * then.len()))
            .and_then(|n| n.checked_mul(4))
            .ok_or("batch buffer too large")?;
        if max_threads > isize::MAX as usize / 4 || host_bytes > isize::MAX as usize {
            return Err("batch exceeds address space".into());
        }
        unsafe {
            let kernel = Kernel::open(program, device)?;
            let reduce = reduce.map(|p| kernel.load(p).map(|pair| pair.1)).transpose()?;
            let then = then.iter()
                .map(|p| kernel.load(p).map(|pair| (pair.1, p.arrays.len() == 2)))
                .collect::<Result<Vec<_>>>()?;
            let mut pipe = Self {
                kernel, reduce, then, fields, capacity, max_threads, table_len,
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
                    status: d.alloc_empty((2 + pipe.then.len()) * 4)?,
                    table: d.alloc(&arrays)?,
                    lengths: d.alloc_empty(count * 4)?,
                    scalars: d.alloc_empty(4)?,
                };
                let mut stages = Vec::with_capacity(pipe.then.len());
                let mut input = args.out;
                for (index, &(_, reads_table)) in pipe.then.iter().enumerate() {
                    let pointers = if reads_table { vec![shared, input] } else { vec![input] };
                    input = d.alloc_empty(capacity * 4)?;
                    stages.push(Arguments {
                        out: input,
                        status: args.status + 4 * (2 + index as u64),
                        table: d.alloc(&pointers)?,
                        lengths: d.alloc_empty(pointers.len() * 4)?,
                        scalars: args.scalars,
                    });
                }
                let mut stream = std::ptr::null_mut();
                let mut host = std::ptr::null_mut();
                d.check((d.stream_create)(&mut stream, 1))?;
                d.check((d.host_alloc)(&mut host, host_bytes, 0))?;
                pipe.lanes.push(Lane { stream, host: host.cast(), arrays, args, then: stages, rows: 0 });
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
        // Từ đầu khối ghim: các mã lỗi, độ dài các mảng, parts, độ dài mảng của
        // từng bước nối, các cột, kết quả.
        // Mọi chỉ số bị chặn bởi capacity, fields và max_threads lúc mở.
        let (faults, header) = (lane.faults(), lane.header());
        unsafe {
            let meta = lane.host.add(faults);
            *meta = self.table_len;
            *meta.add(count) = parts as u32;
            for j in 1..count {
                *meta.add(j) = if j <= self.fields { rows } else { self.max_threads } as u32;
            }
            let stage_lengths = meta.add(count + 1);
            for (index, &(_, reads_table)) in self.then.iter().enumerate() {
                let pair = stage_lengths.add(2 * index);
                *pair = if reads_table { self.table_len } else { rows as u32 };
                *pair.add(1) = rows as u32;
            }
            let data = lane.host.add(header);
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
            d.check((d.zero_async)(args.status, 0, faults * 4, s))?;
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
            let mut answers = args.out;
            for (index, (&(function, reads_table), stage)) in self.then.iter().zip(&lane.then).enumerate() {
                let arrays = if reads_table { 2 } else { 1 };
                d.check((d.upload_async)(stage.lengths, stage_lengths.add(2 * index).cast(), arrays * 4, s))?;
                self.kernel.enqueue(function, stage, rows as u32, s, false)?;
                answers = stage.out;
            }
            d.check((d.download_async)(lane.host.cast(), args.status, faults * 4, s))?;
            d.check((d.download_async)(data.add(words.len()).cast(), answers, rows * 4, s))?;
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
            // Lỗi của bước sớm nhất được báo trước.
            for index in 0..lane.faults() {
                fault(*lane.host.add(index) as i32)?;
            }
            let out = lane.host.add(lane.header() + rows * self.fields);
            Ok(std::slice::from_raw_parts(out, rows).to_vec())
        }
    }
}
