//! A one-item mailbox where a new message replaces an unread one.
//!
//! Holding an arrow key asks for frames faster than they decode; only the newest request matters.

use std::sync::{Condvar, Mutex, PoisonError};

/// Shared between one sender and one worker thread.
#[derive(Debug)]
pub struct Latest<T> {
    state: Mutex<Slot<T>>,
    ready: Condvar,
}

#[derive(Debug)]
struct Slot<T> {
    value: Option<T>,
    closed: bool,
}

impl<T> Default for Latest<T> {
    fn default() -> Self {
        Self { state: Mutex::default(), ready: Condvar::new() }
    }
}

impl<T> Default for Slot<T> {
    fn default() -> Self {
        Self { value: None, closed: false }
    }
}

impl<T> Latest<T> {
    /// Stores `value`, dropping any message not taken yet.
    pub fn put(&self, value: T) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).value = Some(value);
        self.ready.notify_one();
    }

    /// Waits for the next message; `None` once [`Latest::close`] has been called and nothing is left.
    pub fn take(&self) -> Option<T> {
        let mut slot = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(value) = slot.value.take() {
                return Some(value);
            }
            if slot.closed {
                return None;
            }
            slot = self.ready.wait(slot).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Wakes the worker and makes later [`Latest::take`] calls return `None` once the slot is empty.
    pub fn close(&self) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).closed = true;
        self.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn newest_message_wins() {
        let slot = Latest::default();
        for i in 1..=3 {
            slot.put(i);
        }
        assert_eq!(slot.take(), Some(3));
        slot.put(4);
        slot.close();
        assert_eq!(slot.take(), Some(4));
        assert_eq!(slot.take(), None);
    }

    #[test]
    fn close_wakes_a_waiting_worker() {
        let slot = Arc::new(Latest::<u8>::default());
        let worker = {
            let slot = Arc::clone(&slot);
            std::thread::spawn(move || slot.take())
        };
        slot.close();
        assert_eq!(worker.join().expect("worker does not panic"), None);
    }
}
