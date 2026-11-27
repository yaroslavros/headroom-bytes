use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    allocations: usize,
    reallocations: usize,
}

thread_local! {
    static COUNTS: Cell<Option<Counts>> = const { Cell::new(None) };
}

fn record(update: impl FnOnce(&mut Counts)) {
    let _ = COUNTS.try_with(|cell| {
        if let Some(mut counts) = cell.get() {
            update(&mut counts);
            cell.set(Some(counts));
        }
    });
}

struct CountingAllocator;

// SAFETY: Counting is thread-local and allocation-free. Every operation
// forwards the original layout and pointers to the same system allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(|counts| counts.allocations += 1);
        // SAFETY: The caller provides a valid, nonzero layout. The result may
        // be uninitialized, as permitted by this allocator operation.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(|counts| counts.allocations += 1);
        // SAFETY: The caller provides a valid, nonzero layout. The system
        // allocator initializes the returned allocation to zero on success.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies a live system allocation and its layout.
        // Deallocation does not read its contents.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(|counts| counts.reallocations += 1);
        // SAFETY: The caller supplies a live system allocation, its layout,
        // and a valid new size. The newly added region may be uninitialized.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

pub fn measure<T>(operation: impl FnOnce() -> T) -> (T, Counts) {
    COUNTS.set(Some(Counts::default()));
    let result = operation();
    let counts = COUNTS.take().unwrap();
    (black_box(result), counts)
}
