import re
p='src/gpu.rs'
s=open(p,encoding='utf-8').read()
s=s.replace('pub static COPIES: AtomicU64 = AtomicU64::new(0);',
 'pub static COPIES: AtomicU64 = AtomicU64::new(0);\n/// Bytes currently allocated per Vulkan memory heap (0 = host, 1 = device).\npub static HEAP_USED: [AtomicU64; 4] = [\n    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),\n];')
s=s.replace('    pub size: u64,\n}', '    pub size: u64,\n    pub heap: u32,\n}',1)
s=s.replace('        unsafe { self.device.bind_buffer_memory(buffer, memory, 0)? };\n        ALLOCATED.fetch_add(req.size, Ordering::Relaxed);',
 '        unsafe { self.device.bind_buffer_memory(buffer, memory, 0)? };\n        let heap = self.mem_props.memory_types[idx as usize].heap_index;\n        HEAP_USED[heap as usize].fetch_add(req.size, Ordering::Relaxed);\n        ALLOCATED.fetch_add(req.size, Ordering::Relaxed);')
s=s.replace('        Ok(Buf { buffer, memory, size })', '        Ok(Buf { buffer, memory, size, heap })')
s=s.replace('    pub fn destroy_buffer(&self, b: &Buf) {\n        ALLOCATED.fetch_sub(b.size, Ordering::Relaxed);',
 '    pub fn destroy_buffer(&self, b: &Buf) {\n        HEAP_USED[b.heap as usize].fetch_sub(b.size, Ordering::Relaxed);\n        ALLOCATED.fetch_sub(b.size, Ordering::Relaxed);')
s=s.replace('    pub fn run_timed<F: FnOnce(vk::CommandBuffer)>(&self, f: F)',
 '''    pub fn heap_used(&self) -> String {
        (0..self.mem_props.memory_heap_count as usize)
            .map(|h| format!("heap{h} {:.2} GB", HEAP_USED[h].load(Ordering::Relaxed) as f64 / 1e9))
            .collect::<Vec<_>>().join(", ")
    }

    pub fn run_timed<F: FnOnce(vk::CommandBuffer)>(&self, f: F)''')
open(p,'w',encoding='utf-8',newline='\n').write(s)
print('ok')
