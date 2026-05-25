#![forbid(unsafe_code)]

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{HashMap, HashSet};

const BIT_BLOCK_TARGET: usize = 512;
const BIT_BLOCK_SPLIT: usize = BIT_BLOCK_TARGET * 2;

#[derive(Clone)]
struct FenwickTree {
    tree: Vec<usize>,
}

impl FenwickTree {
    fn new(values: &[usize]) -> Self {
        let mut tree = Self {
            tree: vec![0; values.len() + 1],
        };
        for (index, value) in values.iter().enumerate() {
            tree.add(index, *value);
        }
        tree
    }

    fn add(&mut self, index: usize, delta: usize) {
        let mut i = index + 1;
        while i < self.tree.len() {
            self.tree[i] += delta;
            i += i & (!i + 1);
        }
    }

    fn prefix_sum(&self, end: usize) -> usize {
        let mut i = end.min(self.tree.len() - 1);
        let mut sum = 0usize;
        while i > 0 {
            sum += self.tree[i];
            i &= i - 1;
        }
        sum
    }

    fn lower_bound(&self, target: usize) -> usize {
        if target == 0 {
            return 0;
        }
        let mut index = 0usize;
        let mut bit = 1usize;
        while (bit << 1) < self.tree.len() {
            bit <<= 1;
        }
        let mut sum = 0usize;
        while bit > 0 {
            let next = index + bit;
            if next < self.tree.len() && sum + self.tree[next] < target {
                index = next;
                sum += self.tree[next];
            }
            bit >>= 1;
        }
        index
    }
}

#[derive(Clone)]
struct BitBlock {
    bits: Vec<u64>,
    len: usize,
    ones: usize,
}

impl BitBlock {
    fn new() -> Self {
        Self {
            bits: Vec::new(),
            len: 0,
            ones: 0,
        }
    }

    fn from_bits(values: &[bool]) -> Self {
        let mut block = Self::new();
        for bit in values {
            block.push(*bit);
        }
        block
    }

    fn push(&mut self, bit: bool) {
        if self.len % 64 == 0 {
            self.bits.push(0);
        }
        if bit {
            let word = self.len / 64;
            let offset = self.len % 64;
            self.bits[word] |= 1u64 << offset;
            self.ones += 1;
        }
        self.len += 1;
    }

    fn get(&self, index: usize) -> PyResult<bool> {
        if index >= self.len {
            return Err(PyIndexError::new_err("bit index out of bounds"));
        }
        Ok(((self.bits[index / 64] >> (index % 64)) & 1) == 1)
    }

    fn set(&mut self, index: usize, bit: bool) -> PyResult<()> {
        if index >= self.len {
            return Err(PyIndexError::new_err("bit index out of bounds"));
        }
        let word = index / 64;
        let offset = index % 64;
        let old = ((self.bits[word] >> offset) & 1) == 1;
        if old == bit {
            return Ok(());
        }
        if bit {
            self.bits[word] |= 1u64 << offset;
            self.ones += 1;
        } else {
            self.bits[word] &= !(1u64 << offset);
            self.ones -= 1;
        }
        Ok(())
    }

    fn insert(&mut self, index: usize, bit: bool) -> PyResult<()> {
        if index > self.len {
            return Err(PyIndexError::new_err("bit insert index out of bounds"));
        }
        self.push(false);
        for i in (index..self.len - 1).rev() {
            let prev = self.get(i)?;
            self.set(i + 1, prev)?;
        }
        self.set(index, bit)?;
        Ok(())
    }

    fn split_off(&mut self, at: usize) -> PyResult<Self> {
        if at > self.len {
            return Err(PyIndexError::new_err("bit split index out of bounds"));
        }
        let tail: Vec<bool> = (at..self.len)
            .map(|index| self.get(index))
            .collect::<PyResult<_>>()?;
        let head: Vec<bool> = (0..at)
            .map(|index| self.get(index))
            .collect::<PyResult<_>>()?;
        *self = Self::from_bits(&head);
        Ok(Self::from_bits(&tail))
    }

    fn rank_ones(&self, end: usize) -> PyResult<usize> {
        if end > self.len {
            return Err(PyIndexError::new_err("rank end out of bounds"));
        }
        let full_words = end / 64;
        let rem = end % 64;
        let mut count = self.bits[..full_words]
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>();
        if rem > 0 {
            count += (self.bits[full_words] & ((1u64 << rem) - 1)).count_ones() as usize;
        }
        Ok(count)
    }

    fn select(&self, bit: bool, kth: usize) -> PyResult<Option<usize>> {
        if kth == 0 {
            return Err(PyValueError::new_err("kth must be positive"));
        }
        let mut remaining = kth;
        for (word_index, word) in self.bits.iter().enumerate() {
            let word_start = word_index * 64;
            if word_start >= self.len {
                break;
            }
            let valid_bits = (self.len - word_start).min(64);
            let mask = if valid_bits == 64 {
                u64::MAX
            } else {
                (1u64 << valid_bits) - 1
            };
            let mut candidates = if bit { *word & mask } else { !*word & mask };
            let count = candidates.count_ones() as usize;
            if remaining > count {
                remaining -= count;
                continue;
            }
            while remaining > 1 {
                candidates &= candidates - 1;
                remaining -= 1;
            }
            return Ok(Some(word_start + candidates.trailing_zeros() as usize));
        }
        Ok(None)
    }
}

#[derive(Clone)]
struct DynamicBitVector {
    blocks: Vec<BitBlock>,
    len_tree: FenwickTree,
    ones_tree: FenwickTree,
    zeros_tree: FenwickTree,
    len: usize,
    ones: usize,
}

impl DynamicBitVector {
    fn new(bits: Vec<bool>) -> Self {
        let mut blocks = Vec::new();
        for chunk in bits.chunks(BIT_BLOCK_TARGET) {
            blocks.push(BitBlock::from_bits(chunk));
        }
        if blocks.is_empty() {
            blocks.push(BitBlock::new());
        }
        Self::from_blocks(blocks)
    }

    fn from_blocks(blocks: Vec<BitBlock>) -> Self {
        let len_values: Vec<usize> = blocks.iter().map(|block| block.len).collect();
        let one_values: Vec<usize> = blocks.iter().map(|block| block.ones).collect();
        let zero_values: Vec<usize> = blocks.iter().map(|block| block.len - block.ones).collect();
        let len = len_values.iter().sum();
        let ones = one_values.iter().sum();
        Self {
            blocks,
            len_tree: FenwickTree::new(&len_values),
            ones_tree: FenwickTree::new(&one_values),
            zeros_tree: FenwickTree::new(&zero_values),
            len,
            ones,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> PyResult<bool> {
        let (block_index, offset) = self.find_position(index)?;
        self.blocks[block_index].get(offset)
    }

    fn insert(&mut self, index: usize, bit: bool) -> PyResult<()> {
        if index > self.len {
            return Err(PyIndexError::new_err(
                "bitvector insert index out of bounds",
            ));
        }
        let (block_index, offset) = if index == self.len {
            let last = self.blocks.len() - 1;
            (last, self.blocks[last].len)
        } else {
            self.find_position(index)?
        };
        self.blocks[block_index].insert(offset, bit)?;
        self.len += 1;
        if bit {
            self.ones += 1;
        }
        if self.blocks[block_index].len > BIT_BLOCK_SPLIT {
            let tail = self.blocks[block_index].split_off(BIT_BLOCK_TARGET)?;
            self.blocks.insert(block_index + 1, tail);
            self.rebuild_trees();
        } else {
            self.len_tree.add(block_index, 1);
            if bit {
                self.ones_tree.add(block_index, 1);
            } else {
                self.zeros_tree.add(block_index, 1);
            }
        }
        Ok(())
    }

    fn rank(&self, bit: bool, end: usize) -> PyResult<usize> {
        if end > self.len {
            return Err(PyIndexError::new_err("rank end out of bounds"));
        }
        if end == self.len {
            return Ok(if bit { self.ones } else { self.len - self.ones });
        }
        let (block_index, offset) = self.find_position(end)?;
        let ones_before = self.ones_tree.prefix_sum(block_index);
        let ones = ones_before + self.blocks[block_index].rank_ones(offset)?;
        Ok(if bit { ones } else { end - ones })
    }

    fn select(&self, bit: bool, kth: usize) -> PyResult<Option<usize>> {
        if kth == 0 {
            return Err(PyValueError::new_err("kth must be positive"));
        }
        let total = if bit { self.ones } else { self.len - self.ones };
        if kth > total {
            return Ok(None);
        }
        if bit {
            let block_index = self.ones_tree.lower_bound(kth);
            let before = self.ones_tree.prefix_sum(block_index);
            if let Some(offset) = self.blocks[block_index].select(true, kth - before)? {
                return Ok(Some(self.len_tree.prefix_sum(block_index) + offset));
            }
        } else {
            let block_index = self.zeros_tree.lower_bound(kth);
            let before = self.zeros_tree.prefix_sum(block_index);
            if let Some(offset) = self.blocks[block_index].select(false, kth - before)? {
                return Ok(Some(self.len_tree.prefix_sum(block_index) + offset));
            }
        }
        Ok(None)
    }

    fn find_position(&self, index: usize) -> PyResult<(usize, usize)> {
        if index > self.len {
            return Err(PyIndexError::new_err("bitvector index out of bounds"));
        }
        if index == self.len {
            let last = self.blocks.len() - 1;
            return Ok((last, self.blocks[last].len));
        }
        let block_index = self.len_tree.lower_bound(index + 1);
        let block_start = self.len_tree.prefix_sum(block_index);
        Ok((block_index, index - block_start))
    }

    fn rebuild_trees(&mut self) {
        let rebuilt = Self::from_blocks(self.blocks.clone());
        self.len_tree = rebuilt.len_tree;
        self.ones_tree = rebuilt.ones_tree;
        self.zeros_tree = rebuilt.zeros_tree;
        self.len = rebuilt.len;
        self.ones = rebuilt.ones;
    }
}

#[derive(Clone)]
struct DynamicWaveletMatrix {
    values: Vec<u64>,
    max_bit: usize,
    layers: Vec<DynamicBitVector>,
    zeros: Vec<usize>,
}

impl DynamicWaveletMatrix {
    fn new(values: Vec<u64>, max_bit: usize) -> PyResult<Self> {
        let mut matrix = Self {
            values,
            max_bit,
            layers: Vec::new(),
            zeros: Vec::new(),
        };
        for value in &matrix.values {
            matrix.check_value(*value)?;
        }
        matrix.rebuild_layers();
        Ok(matrix)
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn insert(&mut self, index: usize, value: u64) -> PyResult<()> {
        if index > self.values.len() {
            return Err(PyIndexError::new_err("index out of bounds"));
        }
        self.check_value(value)?;
        self.values.insert(index, value);
        self.insert_layers(index, value)?;
        Ok(())
    }

    fn extend(&mut self, values: &[u64]) -> PyResult<()> {
        for value in values {
            self.insert(self.values.len(), *value)?;
        }
        Ok(())
    }

    fn extend_rebuild(&mut self, values: &[u64]) -> PyResult<()> {
        for value in values {
            self.check_value(*value)?;
        }
        self.values.extend_from_slice(values);
        self.rebuild_layers();
        Ok(())
    }

    fn access(&self, index: usize) -> PyResult<u64> {
        if index >= self.values.len() {
            return Err(PyIndexError::new_err("index out of bounds"));
        }
        let mut position = index;
        let mut value = 0u64;
        for level in 0..self.max_bit {
            let layer = &self.layers[level];
            let bit = layer.get(position)?;
            value <<= 1;
            if bit {
                value |= 1;
                position = self.zeros[level] + layer.rank(true, position)?;
            } else {
                position = layer.rank(false, position)?;
            }
        }
        Ok(value)
    }

    fn rank(&self, value: u64, end: usize) -> PyResult<usize> {
        if end > self.values.len() {
            return Err(PyIndexError::new_err("end out of bounds"));
        }
        self.check_value(value)?;
        if self.max_bit == 0 {
            return Ok(end);
        }
        let mut left = 0usize;
        let mut right = end;
        for level in 0..self.max_bit {
            let bit = bit_at(value, self.max_bit, level);
            let layer = &self.layers[level];
            if bit {
                let zero_count = self.zeros[level];
                left = zero_count + layer.rank(true, left)?;
                right = zero_count + layer.rank(true, right)?;
            } else {
                left = layer.rank(false, left)?;
                right = layer.rank(false, right)?;
            }
        }
        Ok(right - left)
    }

    fn select(&self, value: u64, kth: usize) -> PyResult<Option<usize>> {
        if kth == 0 {
            return Err(PyValueError::new_err("kth must be positive"));
        }
        self.check_value(value)?;
        let total = self.rank(value, self.values.len())?;
        if kth > total {
            return Ok(None);
        }
        if self.max_bit == 0 {
            return Ok(Some(kth - 1));
        }
        let mut left = 0usize;
        let mut right = self.values.len();
        for level in 0..self.max_bit {
            let bit = bit_at(value, self.max_bit, level);
            let layer = &self.layers[level];
            if bit {
                let zero_count = self.zeros[level];
                left = zero_count + layer.rank(true, left)?;
                right = zero_count + layer.rank(true, right)?;
            } else {
                left = layer.rank(false, left)?;
                right = layer.rank(false, right)?;
            }
        }
        debug_assert!(right >= left + kth);
        let mut position = left + kth - 1;
        for level in (0..self.max_bit).rev() {
            let bit = bit_at(value, self.max_bit, level);
            let layer = &self.layers[level];
            position = if bit {
                let zero_count = self.zeros[level];
                layer
                    .select(true, position - zero_count + 1)?
                    .ok_or_else(|| PyIndexError::new_err("selected bit not found"))?
            } else {
                layer
                    .select(false, position + 1)?
                    .ok_or_else(|| PyIndexError::new_err("selected bit not found"))?
            };
        }
        Ok(Some(position))
    }

    fn contains_in_range(&self, value: u64, start: usize, end: usize) -> PyResult<bool> {
        if start > end || end > self.values.len() {
            return Err(PyIndexError::new_err("range out of bounds"));
        }
        Ok(self.rank(value, end)? - self.rank(value, start)? > 0)
    }

    fn check_value(&self, value: u64) -> PyResult<()> {
        if self.max_bit < 64 && value >= (1u64 << self.max_bit) {
            return Err(PyValueError::new_err(format!(
                "value {value} exceeds max_bit={}",
                self.max_bit
            )));
        }
        Ok(())
    }

    fn rebuild_layers(&mut self) {
        self.layers.clear();
        self.zeros.clear();
        let mut ordered = self.values.clone();
        for level in 0..self.max_bit {
            let mut layer_bits = Vec::with_capacity(ordered.len());
            let mut zero_values = Vec::new();
            let mut one_values = Vec::new();
            for value in ordered {
                let bit = bit_at(value, self.max_bit, level);
                layer_bits.push(bit);
                if bit {
                    one_values.push(value);
                } else {
                    zero_values.push(value);
                }
            }
            self.zeros.push(zero_values.len());
            zero_values.extend(one_values);
            ordered = zero_values;
            self.layers.push(DynamicBitVector::new(layer_bits));
        }
    }

    fn insert_layers(&mut self, mut position: usize, value: u64) -> PyResult<()> {
        for level in 0..self.max_bit {
            let bit = bit_at(value, self.max_bit, level);
            let layer = &mut self.layers[level];
            if position > layer.len() {
                return Err(PyIndexError::new_err(
                    "DWM layer insert position out of bounds",
                ));
            }
            let next_position = if bit {
                self.zeros[level] + layer.rank(true, position)?
            } else {
                let next = layer.rank(false, position)?;
                self.zeros[level] += 1;
                next
            };
            layer.insert(position, bit)?;
            position = next_position;
        }
        Ok(())
    }
}

#[pyclass]
#[derive(Clone)]
struct RustMemoryEntry {
    #[pyo3(get)]
    memory_id: String,
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    signature_start: usize,
    #[pyo3(get)]
    signature_end: usize,
}

#[pymethods]
impl RustMemoryEntry {
    fn __repr__(&self) -> String {
        format!(
            "RustMemoryEntry(memory_id={:?}, start={}, end={}, signature_start={}, signature_end={})",
            self.memory_id, self.start, self.end, self.signature_start, self.signature_end
        )
    }
}

#[pyclass]
struct RustSearchResult {
    #[pyo3(get)]
    memory_id: String,
    #[pyo3(get)]
    score: f64,
    #[pyo3(get)]
    matched_signatures: usize,
    #[pyo3(get)]
    query_signatures: usize,
    #[pyo3(get)]
    best_distance: Option<u32>,
}

#[pymethods]
impl RustSearchResult {
    fn __repr__(&self) -> String {
        format!(
            "RustSearchResult(memory_id={:?}, score={:.4}, matched_signatures={}, query_signatures={}, best_distance={:?})",
            self.memory_id,
            self.score,
            self.matched_signatures,
            self.query_signatures,
            self.best_distance
        )
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn usize_below(&mut self, upper: usize) -> usize {
        (self.next_u64() % upper as u64) as usize
    }

    fn bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

#[pyclass]
struct RustRandomIndexingSignature {
    dimension: usize,
    signature_bits: usize,
    non_zero: usize,
    window_size: usize,
    seed: u64,
    projection_non_zero: usize,
    base_cache: HashMap<u64, Vec<(usize, i32)>>,
    projection_cache: HashMap<usize, Vec<(usize, i32)>>,
}

#[pymethods]
impl RustRandomIndexingSignature {
    #[new]
    #[pyo3(signature = (dimension=1024, signature_bits=64, non_zero=8, window_size=4, seed=13, projection_non_zero=16))]
    fn new(
        dimension: usize,
        signature_bits: usize,
        non_zero: usize,
        window_size: usize,
        seed: u64,
        projection_non_zero: usize,
    ) -> PyResult<Self> {
        if dimension == 0 {
            return Err(PyValueError::new_err("dimension must be positive"));
        }
        if signature_bits == 0 || signature_bits > 64 {
            return Err(PyValueError::new_err("signature_bits must be in [1, 64]"));
        }
        if non_zero == 0 || non_zero > dimension {
            return Err(PyValueError::new_err("non_zero must be in (0, dimension]"));
        }
        if projection_non_zero == 0 || projection_non_zero > dimension {
            return Err(PyValueError::new_err(
                "projection_non_zero must be in (0, dimension]",
            ));
        }
        Ok(Self {
            dimension,
            signature_bits,
            non_zero,
            window_size,
            seed,
            projection_non_zero,
            base_cache: HashMap::new(),
            projection_cache: HashMap::new(),
        })
    }

    fn signatures(&mut self, token_ids: Vec<u64>) -> PyResult<Vec<u64>> {
        self.ensure_projections();
        self.signatures_with_cached_projections(token_ids)
    }

    fn signatures_batch(&mut self, token_batches: Vec<Vec<u64>>) -> PyResult<Vec<Vec<u64>>> {
        self.ensure_projections();
        token_batches
            .into_iter()
            .map(|token_ids| self.signatures_with_cached_projections(token_ids))
            .collect()
    }
}

impl RustRandomIndexingSignature {
    fn signatures_with_cached_projections(&mut self, token_ids: Vec<u64>) -> PyResult<Vec<u64>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut context = vec![0i32; self.dimension];
        let initial_end = (self.window_size + 1).min(token_ids.len());
        for token_id in &token_ids[..initial_end] {
            self.add_base_vector(&mut context, *token_id, 1);
        }

        let mut signatures = Vec::with_capacity(token_ids.len());
        for index in 0..token_ids.len() {
            signatures.push(self.signature_from_context(&context));

            if index >= self.window_size {
                self.add_base_vector(&mut context, token_ids[index - self.window_size], -1);
            }
            let add_index = index + self.window_size + 1;
            if add_index < token_ids.len() {
                self.add_base_vector(&mut context, token_ids[add_index], 1);
            }
        }
        Ok(signatures)
    }

    fn signature_from_context(&self, context: &[i32]) -> u64 {
        let mut signature = 0u64;
        for bit_index in 0..self.signature_bits {
            let mut score = 0i32;
            for (dim, sign) in &self.projection_cache[&bit_index] {
                score += context[*dim] * *sign;
            }
            if score > 0 {
                signature |= 1u64 << bit_index;
            }
        }
        signature
    }

    fn add_base_vector(&mut self, context: &mut [i32], token_id: u64, weight: i32) {
        for (dim, sign) in self.base_vector(token_id) {
            context[dim] += sign * weight;
        }
    }

    fn ensure_projections(&mut self) {
        for bit_index in 0..self.signature_bits {
            if !self.projection_cache.contains_key(&bit_index) {
                self.insert_projection(bit_index);
            }
        }
    }

    fn base_vector(&mut self, token_id: u64) -> Vec<(usize, i32)> {
        if let Some(vector) = self.base_cache.get(&token_id) {
            return vector.clone();
        }
        let mut rng = SplitMix64::new(mix_seed(self.seed, 0xBACE_BA5E, token_id));
        let dims = sample_unique(&mut rng, self.dimension, self.non_zero);
        let mut signs = vec![1i32; self.non_zero / 2];
        signs.resize(self.non_zero, -1);
        shuffle(&mut rng, &mut signs);
        let vector = dims.into_iter().zip(signs).collect::<Vec<_>>();
        self.base_cache.insert(token_id, vector.clone());
        vector
    }

    fn insert_projection(&mut self, bit_index: usize) {
        let mut rng = SplitMix64::new(mix_seed(self.seed, 0xC0DE_CAFE, bit_index as u64));
        let dims = sample_unique(&mut rng, self.dimension, self.projection_non_zero);
        let vector = dims
            .into_iter()
            .map(|dim| (dim, if rng.bool() { 1 } else { -1 }))
            .collect::<Vec<_>>();
        self.projection_cache.insert(bit_index, vector);
    }
}

#[pyclass]
struct HippocampusRustIndex {
    content: DynamicWaveletMatrix,
    signatures: DynamicWaveletMatrix,
    entries: Vec<RustMemoryEntry>,
    starts: Vec<usize>,
    entry_by_id: HashMap<String, usize>,
    signature_bits: usize,
    enumerate_limit: usize,
}

#[pymethods]
impl HippocampusRustIndex {
    #[new]
    #[pyo3(signature = (content_max_bit=32, signature_bits=64, enumerate_limit=4096))]
    fn new(
        content_max_bit: usize,
        signature_bits: usize,
        enumerate_limit: usize,
    ) -> PyResult<Self> {
        if content_max_bit == 0 || content_max_bit > 64 {
            return Err(PyValueError::new_err("content_max_bit must be in [1, 64]"));
        }
        if signature_bits == 0 || signature_bits > 64 {
            return Err(PyValueError::new_err("signature_bits must be in [1, 64]"));
        }
        Ok(Self {
            content: DynamicWaveletMatrix::new(Vec::new(), content_max_bit)?,
            signatures: DynamicWaveletMatrix::new(Vec::new(), signature_bits)?,
            entries: Vec::new(),
            starts: Vec::new(),
            entry_by_id: HashMap::new(),
            signature_bits,
            enumerate_limit,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (content_values, signature_values, entries, content_max_bit=32, signature_bits=64, enumerate_limit=4096))]
    fn from_parts(
        content_values: Vec<u64>,
        signature_values: Vec<u64>,
        entries: Vec<(String, usize, usize, usize, usize)>,
        content_max_bit: usize,
        signature_bits: usize,
        enumerate_limit: usize,
    ) -> PyResult<Self> {
        let mut index = Self {
            content: DynamicWaveletMatrix::new(content_values, content_max_bit)?,
            signatures: DynamicWaveletMatrix::new(signature_values, signature_bits)?,
            entries: Vec::new(),
            starts: Vec::new(),
            entry_by_id: HashMap::new(),
            signature_bits,
            enumerate_limit,
        };
        for (memory_id, start, end, signature_start, signature_end) in entries {
            index.add_existing_entry(memory_id, start, end, signature_start, signature_end)?;
        }
        Ok(index)
    }

    fn append(
        &mut self,
        memory_id: String,
        token_ids: Vec<u64>,
        signature_ids: Vec<u64>,
    ) -> PyResult<RustMemoryEntry> {
        if token_ids.len() != signature_ids.len() {
            return Err(PyValueError::new_err(
                "token_ids and signature_ids must have the same length",
            ));
        }
        if self.entry_by_id.contains_key(&memory_id) {
            return Err(PyValueError::new_err("memory_id already exists"));
        }
        let start = self.content.len();
        let end = start + token_ids.len();
        let signature_start = self.signatures.len();
        let signature_end = signature_start + signature_ids.len();
        self.content.extend(&token_ids)?;
        self.signatures.extend(&signature_ids)?;
        let entry = RustMemoryEntry {
            memory_id,
            start,
            end,
            signature_start,
            signature_end,
        };
        self.entry_by_id
            .insert(entry.memory_id.clone(), self.entries.len());
        self.starts.push(start);
        self.entries.push(entry.clone());
        Ok(entry)
    }

    fn append_many(
        &mut self,
        memories: Vec<(String, Vec<u64>, Vec<u64>)>,
    ) -> PyResult<Vec<RustMemoryEntry>> {
        let mut seen_ids = HashSet::new();
        let mut content_values = Vec::new();
        let mut signature_values = Vec::new();
        let mut entries = Vec::with_capacity(memories.len());
        let mut content_position = self.content.len();
        let mut signature_position = self.signatures.len();

        for (memory_id, token_ids, signature_ids) in memories {
            if token_ids.len() != signature_ids.len() {
                return Err(PyValueError::new_err(
                    "token_ids and signature_ids must have the same length",
                ));
            }
            if self.entry_by_id.contains_key(&memory_id) || !seen_ids.insert(memory_id.clone()) {
                return Err(PyValueError::new_err("memory_id already exists"));
            }
            let entry = RustMemoryEntry {
                memory_id,
                start: content_position,
                end: content_position + token_ids.len(),
                signature_start: signature_position,
                signature_end: signature_position + signature_ids.len(),
            };
            content_position = entry.end;
            signature_position = entry.signature_end;
            content_values.extend(token_ids);
            signature_values.extend(signature_ids);
            entries.push(entry);
        }

        self.content.extend_rebuild(&content_values)?;
        self.signatures.extend_rebuild(&signature_values)?;
        for entry in &entries {
            self.entry_by_id
                .insert(entry.memory_id.clone(), self.entries.len());
            self.starts.push(entry.start);
            self.entries.push(entry.clone());
        }
        Ok(entries)
    }

    fn reconstruct_token_ids(&self, memory_id: &str) -> PyResult<Vec<u64>> {
        let entry = self.entry(memory_id)?;
        let mut token_ids = Vec::with_capacity(entry.end - entry.start);
        for index in entry.start..entry.end {
            token_ids.push(self.content.access(index)?);
        }
        Ok(token_ids)
    }

    #[pyo3(signature = (query_signatures, radius, top_k=5, min_matches=1, lexical_scores=None))]
    fn search(
        &self,
        query_signatures: Vec<u64>,
        radius: u32,
        top_k: usize,
        min_matches: usize,
        lexical_scores: Option<HashMap<String, f64>>,
    ) -> PyResult<Vec<RustSearchResult>> {
        if query_signatures.is_empty() {
            return Ok(Vec::new());
        }
        let mut candidate_distances: HashMap<String, Vec<u32>> = HashMap::new();
        let unique_query_signatures = dedupe(query_signatures.clone());
        for query_signature in unique_query_signatures {
            for (position, distance) in self.find_signature_positions(query_signature, radius)? {
                if let Some(entry) = self.entry_at_signature_position(position) {
                    candidate_distances
                        .entry(entry.memory_id.clone())
                        .or_default()
                        .push(distance);
                }
            }
        }

        let mut results = Vec::new();
        for (memory_id, distances) in candidate_distances {
            let entry = self.entry(&memory_id)?;
            let matched = self.count_validated_matches(entry, &query_signatures, radius)?;
            if matched < min_matches {
                continue;
            }
            let best_distance = distances.iter().min().copied();
            let lexical_score = lexical_scores
                .as_ref()
                .and_then(|scores| scores.get(&memory_id))
                .copied()
                .unwrap_or(0.0);
            let match_score = matched as f64 / query_signatures.len() as f64;
            let distance_penalty =
                best_distance.unwrap_or(0) as f64 / self.signature_bits.max(1) as f64;
            results.push(RustSearchResult {
                memory_id,
                score: match_score + 0.2 * lexical_score - distance_penalty,
                matched_signatures: matched,
                query_signatures: query_signatures.len(),
                best_distance,
            });
        }
        results.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| right.matched_signatures.cmp(&left.matched_signatures))
                .then_with(|| left.best_distance.cmp(&right.best_distance))
        });
        results.truncate(top_k);
        Ok(results)
    }

    fn content_values(&self) -> Vec<u64> {
        self.content.values.clone()
    }

    fn signature_values(&self) -> Vec<u64> {
        self.signatures.values.clone()
    }

    fn entries(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let rows = PyList::empty(py);
        for entry in &self.entries {
            let row = PyDict::new(py);
            row.set_item("memory_id", &entry.memory_id)?;
            row.set_item("start", entry.start)?;
            row.set_item("end", entry.end)?;
            row.set_item("signature_start", entry.signature_start)?;
            row.set_item("signature_end", entry.signature_end)?;
            rows.append(row)?;
        }
        Ok(rows.unbind())
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn token_len(&self) -> usize {
        self.content.len()
    }

    fn signature_len(&self) -> usize {
        self.signatures.len()
    }

    fn debug_content_access(&self, index: usize) -> PyResult<u64> {
        self.content.access(index)
    }

    fn debug_content_rank(&self, value: u64, end: usize) -> PyResult<usize> {
        self.content.rank(value, end)
    }

    fn debug_content_select(&self, value: u64, kth: usize) -> PyResult<Option<usize>> {
        self.content.select(value, kth)
    }

    fn debug_content_insert(&mut self, index: usize, value: u64) -> PyResult<()> {
        self.content.insert(index, value)
    }
}

impl HippocampusRustIndex {
    fn add_existing_entry(
        &mut self,
        memory_id: String,
        start: usize,
        end: usize,
        signature_start: usize,
        signature_end: usize,
    ) -> PyResult<()> {
        if self.entry_by_id.contains_key(&memory_id) {
            return Err(PyValueError::new_err("duplicate memory_id"));
        }
        if start > end || end > self.content.len() {
            return Err(PyIndexError::new_err("content range out of bounds"));
        }
        if signature_start > signature_end || signature_end > self.signatures.len() {
            return Err(PyIndexError::new_err("signature range out of bounds"));
        }
        let entry = RustMemoryEntry {
            memory_id,
            start,
            end,
            signature_start,
            signature_end,
        };
        self.entry_by_id
            .insert(entry.memory_id.clone(), self.entries.len());
        self.starts.push(start);
        self.entries.push(entry);
        Ok(())
    }

    fn entry(&self, memory_id: &str) -> PyResult<&RustMemoryEntry> {
        let index = self
            .entry_by_id
            .get(memory_id)
            .ok_or_else(|| PyValueError::new_err("memory_id not found"))?;
        Ok(&self.entries[*index])
    }

    fn entry_at_signature_position(&self, position: usize) -> Option<&RustMemoryEntry> {
        let index = self
            .entries
            .partition_point(|entry| entry.signature_start <= position);
        if index == 0 {
            return None;
        }
        let entry = &self.entries[index - 1];
        if entry.signature_start <= position && position < entry.signature_end {
            Some(entry)
        } else {
            None
        }
    }

    fn find_signature_positions(
        &self,
        query_signature: u64,
        radius: u32,
    ) -> PyResult<Vec<(usize, u32)>> {
        if radius == 0 {
            return self.exact_signature_positions(query_signature);
        }
        if self.can_enumerate_hamming_ball(radius) {
            let mut matches = Vec::new();
            let mut seen_positions = HashSet::new();
            for candidate in self.hamming_neighbors(query_signature, radius) {
                let distance = hamming_distance(query_signature, candidate);
                for (position, _) in self.exact_signature_positions(candidate)? {
                    if seen_positions.insert(position) {
                        matches.push((position, distance));
                    }
                }
            }
            return Ok(matches);
        }
        Ok(self
            .signatures
            .values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                let distance = hamming_distance(query_signature, *value);
                (distance <= radius).then_some((index, distance))
            })
            .collect())
    }

    fn exact_signature_positions(&self, signature: u64) -> PyResult<Vec<(usize, u32)>> {
        let total = self.signatures.rank(signature, self.signatures.len())?;
        let mut matches = Vec::with_capacity(total);
        for kth in 1..=total {
            if let Some(position) = self.signatures.select(signature, kth)? {
                matches.push((position, 0));
            }
        }
        Ok(matches)
    }

    fn count_validated_matches(
        &self,
        entry: &RustMemoryEntry,
        query_signatures: &[u64],
        radius: u32,
    ) -> PyResult<usize> {
        let mut count = 0usize;
        for query_signature in query_signatures {
            if self.span_has_signature(entry, *query_signature, radius)? {
                count += 1;
            }
        }
        Ok(count)
    }

    fn span_has_signature(
        &self,
        entry: &RustMemoryEntry,
        query_signature: u64,
        radius: u32,
    ) -> PyResult<bool> {
        if radius == 0 {
            return self.signatures.contains_in_range(
                query_signature,
                entry.signature_start,
                entry.signature_end,
            );
        }
        if self.can_enumerate_hamming_ball(radius) {
            for candidate in self.hamming_neighbors(query_signature, radius) {
                if self.signatures.contains_in_range(
                    candidate,
                    entry.signature_start,
                    entry.signature_end,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        Ok(
            self.signatures.values[entry.signature_start..entry.signature_end]
                .iter()
                .any(|value| hamming_distance(query_signature, *value) <= radius),
        )
    }

    fn can_enumerate_hamming_ball(&self, radius: u32) -> bool {
        let mut count = 0usize;
        for bits in 0..=radius as usize {
            count = count.saturating_add(combinations(self.signature_bits, bits));
            if count > self.enumerate_limit {
                return false;
            }
        }
        true
    }

    fn hamming_neighbors(&self, signature: u64, radius: u32) -> Vec<u64> {
        let mut result = vec![signature];
        for distance in 1..=radius as usize {
            let mut current = Vec::with_capacity(distance);
            self.collect_neighbors(signature, distance, 0, &mut current, &mut result);
        }
        result
    }

    fn collect_neighbors(
        &self,
        signature: u64,
        distance: usize,
        start: usize,
        current: &mut Vec<usize>,
        result: &mut Vec<u64>,
    ) {
        if current.len() == distance {
            let mut mask = 0u64;
            for bit in current.iter() {
                mask |= 1u64 << bit;
            }
            result.push(signature ^ mask);
            return;
        }
        let remaining = distance - current.len();
        for bit in start..=self.signature_bits - remaining {
            current.push(bit);
            self.collect_neighbors(signature, distance, bit + 1, current, result);
            current.pop();
        }
    }
}

fn hamming_distance(left: u64, right: u64) -> u32 {
    (left ^ right).count_ones()
}

fn bit_at(value: u64, max_bit: usize, level: usize) -> bool {
    ((value >> (max_bit - level - 1)) & 1) == 1
}

fn combinations(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut result = 1usize;
    for i in 0..k {
        result = result.saturating_mul(n - i) / (i + 1);
    }
    result
}

fn dedupe(values: Vec<u64>) -> Vec<u64> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for value in values {
        if seen.insert(value) {
            result.push(value);
        }
    }
    result
}

fn mix_seed(seed: u64, namespace: u64, value: u64) -> u64 {
    let mut mixed = seed ^ namespace.rotate_left(17) ^ value.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    mixed ^ (mixed >> 33)
}

fn sample_unique(rng: &mut SplitMix64, upper: usize, count: usize) -> Vec<usize> {
    let mut selected = HashSet::with_capacity(count);
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let value = rng.usize_below(upper);
        if selected.insert(value) {
            values.push(value);
        }
    }
    values
}

fn shuffle<T>(rng: &mut SplitMix64, values: &mut [T]) {
    for index in (1..values.len()).rev() {
        values.swap(index, rng.usize_below(index + 1));
    }
}

#[pymodule]
fn hippocampus_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HippocampusRustIndex>()?;
    m.add_class::<RustRandomIndexingSignature>()?;
    m.add_class::<RustMemoryEntry>()?;
    m.add_class::<RustSearchResult>()?;
    Ok(())
}
