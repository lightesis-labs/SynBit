SynBit kernel = ONE Python function, run once per thread t=0..n-1. Return value of thread t -> out[t].
def k(t: index, <params>) -> i32|u32|f32|None
params: scalars i32 u32 f32; arrays i32s u32s f32s (shared by all threads, len(a), a[i], a[i]=v, a[i]+=v).
Statements: assignment, +=, if/elif/else, while, for v in range(stop | start,stop | start,stop,step) (step = nonzero integer literal), and/or/not, break, continue, return.
Trong biểu thức chỉ gọi hàm đổi kiểu, `len(a)`, `min(a,b)`, `max(a,b)`. Khi bằng nhau hoặc gặp NaN, giữ đối số đầu như Python. Không dùng lớp, từ điển, chuỗi hoặc vòng for ngoài range.
min/max inside the right side of and/or may not contain an array access (assign it first). Write float literals as floats: max(x, 0.0).
Casts: i32(x) u32(x) f32(x). Ints wrap at 32 bits. x//0 and x%0 are defined (0). Floats are IEEE f32, no fused multiply-add.
Faults (reported, never crash): out-of-bounds index, loop budget exhausted (backward jumps per thread, default 16777216).
Các luồng dùng chung mảng. Nếu mỗi luồng ghi vào ô riêng, dùng phép gán thường. Nếu nhiều luồng cùng cập nhật một ô của `i32s` hoặc `u32s`, dùng một trong ba câu lệnh `atomic_add(a,i,v)`, `atomic_min(a,i,v)`, `atomic_max(a,i,v)`. Chúng không trả về giá trị. Giữ cùng một phép cho mỗi ô trong một lần chạy rồi đọc kết quả ở lần chạy sau. `a[i] += v` có thể làm mất lượt cộng. Xem [hướng dẫn](ATOMIC.md).
