use lopdf::{Dictionary, Document, Object, ObjectId, Stream, StringFormat};
use crate::par::*;
use std::collections::{HashMap, HashSet};

const FLAT_REMAP_LIMIT: u32 = 500_000;
const MAX_DICT_ROUNDS: usize = 4;

#[derive(Debug, Default, Clone)]
pub struct DedupStats {
    pub merged_streams: usize,
    pub merged_dicts: usize,
    pub bytes_saved: usize,
}

/// Cumulative, path-resolving remap table shared across all bottom-up dedup rounds.
/// Uses an O(1) flat `Vec<u32>` for generation-0 documents with `max_id < 500_000`,
/// falling back to `HashMap` otherwise. Because canonical IDs are always strictly smaller
/// than duplicate IDs (`canonical < old`), chains are strictly decreasing and acyclic.
enum CumulativeRemap {
    Flat {
        table: Vec<u32>,
        count: usize,
    },
    Map(HashMap<ObjectId, ObjectId>),
}

impl CumulativeRemap {
    fn new(doc: &Document) -> Self {
        let max_id = doc.objects.keys().next_back().map(|&(n, _)| n).unwrap_or(0);
        let all_gen0 = doc.objects.keys().all(|&(_, g)| g == 0);
        if all_gen0 && max_id < FLAT_REMAP_LIMIT {
            CumulativeRemap::Flat {
                table: vec![0u32; max_id as usize + 1],
                count: 0,
            }
        } else {
            CumulativeRemap::Map(HashMap::new())
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            CumulativeRemap::Flat { count, .. } => *count == 0,
            CumulativeRemap::Map(map) => map.is_empty(),
        }
    }

    #[inline(always)]
    fn insert(&mut self, old: ObjectId, canonical: ObjectId) {
        match self {
            CumulativeRemap::Flat { table, count } => {
                debug_assert_eq!(old.1, 0);
                debug_assert_eq!(canonical.1, 0);
                let slot = &mut table[old.0 as usize];
                if *slot == 0 {
                    *count += 1;
                }
                *slot = canonical.0;
            }
            CumulativeRemap::Map(map) => {
                map.insert(old, canonical);
            }
        }
    }

    #[inline(always)]
    fn is_remapped(&self, id: ObjectId) -> bool {
        match self {
            CumulativeRemap::Flat { table, .. } => {
                id.1 == 0 && table.get(id.0 as usize).copied().unwrap_or(0) != 0
            }
            CumulativeRemap::Map(map) => map.contains_key(&id),
        }
    }

    /// Follows any multi-round merge chain (`c -> b -> a`) to the final canonical ID.
    #[inline(always)]
    fn resolve(&self, mut id: ObjectId) -> ObjectId {
        match self {
            CumulativeRemap::Flat { table, count } => {
                if *count == 0 || id.1 != 0 {
                    return id;
                }
                while let Some(&next) = table.get(id.0 as usize) {
                    if next == 0 {
                        break;
                    }
                    id.0 = next;
                }
                id
            }
            CumulativeRemap::Map(map) => {
                if map.is_empty() {
                    return id;
                }
                while let Some(&next) = map.get(&id) {
                    id = next;
                }
                id
            }
        }
    }

    /// Returns true iff walking the remap chain from `id` visits any node in `dirty`.
    /// Sound and exact for arbitrary multi-hop transitive merge chains.
    #[inline(always)]
    fn chain_hits_dirty(&self, mut id: ObjectId, dirty: &DirtySet) -> bool {
        match self {
            CumulativeRemap::Flat { table, count } => {
                if *count == 0 || id.1 != 0 {
                    return false;
                }
                while let Some(&next) = table.get(id.0 as usize) {
                    if next == 0 {
                        break;
                    }
                    if dirty.contains(id) {
                        return true;
                    }
                    id.0 = next;
                }
                false
            }
            CumulativeRemap::Map(map) => {
                if map.is_empty() {
                    return false;
                }
                while let Some(&next) = map.get(&id) {
                    if dirty.contains(id) {
                        return true;
                    }
                    id = next;
                }
                false
            }
        }
    }
}

/// Fast O(1) membership set for IDs merged in the immediately preceding round.
enum DirtySet {
    Flat { marks: Vec<u32>, epoch: u32 },
    Map(HashSet<ObjectId>),
}

impl DirtySet {
    fn from_remap(remap: &CumulativeRemap) -> Self {
        match remap {
            CumulativeRemap::Flat { table, .. } => DirtySet::Flat {
                marks: vec![0u32; table.len()],
                epoch: 0,
            },
            CumulativeRemap::Map(_) => DirtySet::Map(HashSet::new()),
        }
    }

    fn reset_with(&mut self, merges: &[(ObjectId, ObjectId)]) {
        match self {
            DirtySet::Flat { marks, epoch } => {
                *epoch = epoch.wrapping_add(1);
                if *epoch == 0 {
                    marks.fill(0);
                    *epoch = 1;
                }
                let e = *epoch;
                for &(old_id, _) in merges {
                    if old_id.1 == 0 {
                        if let Some(slot) = marks.get_mut(old_id.0 as usize) {
                            *slot = e;
                        }
                    }
                }
            }
            DirtySet::Map(set) => {
                set.clear();
                for &(old_id, _) in merges {
                    set.insert(old_id);
                }
            }
        }
    }

    #[inline(always)]
    fn contains(&self, id: ObjectId) -> bool {
        match self {
            DirtySet::Flat { marks, epoch } => {
                id.1 == 0 && marks.get(id.0 as usize).copied().unwrap_or(0) == *epoch
            }
            DirtySet::Map(set) => set.contains(&id),
        }
    }
}

/// Zero-allocation-per-entry exact hash table backed by a single primary entry per 64-bit
/// hash and a tiny overflow vector for genuine 64-bit hash collisions (probability ~1e-15).
struct ExactHashTable<V: Copy> {
    primary: HashMap<u64, V>,
    overflow: Vec<(u64, V)>,
}

impl<V: Copy> ExactHashTable<V> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            primary: HashMap::with_capacity(cap),
            overflow: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.primary.clear();
        self.overflow.clear();
    }

    /// Looks up an equivalent canonical value matching `(hash, is_equal)`.
    /// If found, returns `Some(canonical_val)`; otherwise inserts `val` and returns `None`.
    #[inline]
    fn find_or_insert<F>(&mut self, hash: u64, val: V, mut is_equal: F) -> Option<V>
    where
        F: FnMut(V) -> bool,
    {
        if let Some(&first_val) = self.primary.get(&hash) {
            if is_equal(first_val) {
                return Some(first_val);
            }
            for &(oh, oval) in &self.overflow {
                if oh == hash && is_equal(oval) {
                    return Some(oval);
                }
            }
            self.overflow.push((hash, val));
            None
        } else {
            self.primary.insert(hash, val);
            None
        }
    }
}

enum StreamBucket<'a> {
    One((ObjectId, &'a Stream)),
    Many(Vec<(ObjectId, &'a Stream)>),
}

/// Deduplicates identical streams (images, fonts, ICC profiles, Form XObjects, ToUnicode CMaps)
/// and identical read-only dictionaries/arrays across the entire PDF using:
/// - Two-stage `(length, edge+mid 64-bit fingerprint)` stream filtering + exact/BLAKE3 matching
/// - Structural pre-bucketing `(type_tag, len, key_set_hash)` to skip unique dicts/arrays completely
/// - Zero-allocation order-independent 64-bit structural hashing + exact resolved equality
/// - Direct `&Object`/`&Stream` references (zero BTreeMap lookups across all dedup rounds!)
/// - Leaf-skipping & exact multi-hop dirty-reference bottom-up convergence
/// - Single final document-wide reference rewrite pass
pub fn deduplicate_objects(doc: &mut Document) -> DedupStats {
    let mut stats = DedupStats::default();
    if doc.objects.len() < 2 {
        return stats;
    }

    let mut remap = CumulativeRemap::new(doc);

    // Scoped immutable borrow of `doc.objects`: Phases 1 & 2 hold direct `&Stream`/`&Object`
    // references with ZERO BTreeMap tree lookups!
    {
        let objects = &doc.objects;

        // ------------------------------------------------------------------------
        // Phase 1: Two-stage `(length, edge+mid fingerprint)` stream deduplication
        // ------------------------------------------------------------------------
        let mut len_counts: HashMap<usize, u32> = HashMap::new();
        let mut streams: Vec<(ObjectId, &Stream)> = Vec::new();
        for (&id, obj) in objects {
            let Object::Stream(stream) = obj else {
                continue;
            };
            let obj_type = stream.dict.get(b"Type").ok().and_then(|o| o.as_name().ok());
            if matches!(obj_type, Some(b"ObjStm") | Some(b"XRef")) {
                continue;
            }
            *len_counts.entry(stream.content.len()).or_insert(0) += 1;
            streams.push((id, stream));
        }

        let mut fp_buckets: HashMap<(usize, u64), StreamBucket<'_>> = HashMap::new();
        let mut has_multi_fp = false;
        for (id, stream) in streams {
            let len = stream.content.len();
            if len_counts.get(&len).copied().unwrap_or(0) < 2 {
                continue;
            }
            let fp = stream_edge_fp(&stream.content);
            match fp_buckets.get_mut(&(len, fp)) {
                None => {
                    fp_buckets.insert((len, fp), StreamBucket::One((id, stream)));
                }
                Some(entry) => {
                    has_multi_fp = true;
                    match entry {
                        StreamBucket::One(first) => {
                            let f = *first;
                            *entry = StreamBucket::Many(vec![f, (id, stream)]);
                        }
                        StreamBucket::Many(v) => v.push((id, stream)),
                    }
                }
            }
        }

        if has_multi_fp {
            let mut large_candidates: Vec<(ObjectId, &Stream)> = Vec::new();
            let mut small_buckets: Vec<(usize, Vec<(ObjectId, &Stream)>)> = Vec::new();
            for ((len, _), entry) in fp_buckets {
                let StreamBucket::Many(items) = entry else {
                    continue;
                };
                if items.len() <= 16 {
                    small_buckets.push((len, items));
                } else {
                    large_candidates.extend(items);
                }
            }

            // Sort small buckets by their minimum ID for deterministic canonical assignment
            small_buckets.sort_unstable_by_key(|(_, items)| items[0].0);
            for (len, items) in small_buckets {
                let mut reps: Vec<(ObjectId, &Stream)> = Vec::with_capacity(items.len().min(4));
                for (id, st) in items {
                    let mut matched = None;
                    for &(rep_id, rep) in &reps {
                        if st.content == rep.content
                            && dicts_eq_resolved(&st.dict, &rep.dict, &remap, true)
                        {
                            matched = Some(rep_id);
                            break;
                        }
                    }
                    if let Some(canon) = matched {
                        remap.insert(id, canon);
                        stats.merged_streams += 1;
                        stats.bytes_saved += len;
                    } else {
                        reps.push((id, st));
                    }
                }
            }

            if !large_candidates.is_empty() {
                large_candidates.sort_unstable_by_key(|&(id, _)| id);
                let total_cand_bytes: usize =
                    large_candidates.iter().map(|&(_, s)| s.content.len()).sum();
                let remap_ref: &CumulativeRemap = &remap;

                let hash_one_stream =
                    |&(id, stream): &(ObjectId, &Stream)| -> (ObjectId, [u8; 32], usize) {
                        let len = stream.content.len();
                        let mut hasher = blake3::Hasher::new();
                        hash_dict_blake3(&stream.dict, remap_ref, &mut hasher, true);
                        hasher.update(b"\x00STREAM_DATA\x00");
                        hasher.update(&(len as u64).to_le_bytes());
                        hasher.update(&stream.content);
                        (id, *hasher.finalize().as_bytes(), len)
                    };

                let hashed_streams: Vec<(ObjectId, [u8; 32], usize)> =
                    if large_candidates.len() >= 128 && total_cand_bytes >= 512 * 1024 {
                        large_candidates.par_iter().map(hash_one_stream).collect()
                    } else {
                        large_candidates.iter().map(hash_one_stream).collect()
                    };

                let mut stream_hashes: HashMap<[u8; 32], ObjectId> =
                    HashMap::with_capacity(hashed_streams.len());
                for (id, hash, len) in hashed_streams {
                    if let Some(&canonical_id) = stream_hashes.get(&hash) {
                        remap.insert(id, canonical_id);
                        stats.merged_streams += 1;
                        stats.bytes_saved += len;
                    } else {
                        stream_hashes.insert(hash, id);
                    }
                }
            }
        }

        // ------------------------------------------------------------------------
        // Phase 2: Structurally pre-bucketed, zero-BLAKE3 exact bottom-up dedup
        // ------------------------------------------------------------------------
        let mut bucket_counts: HashMap<(u8, u32, u64), u32> = HashMap::new();
        let mut raw_candidates: Vec<(ObjectId, &Object, (u8, u32, u64))> = Vec::new();

        for (&id, obj) in objects {
            match obj {
                Object::Dictionary(dict) => {
                    if let Some(tag) = classify_safe_dedup_dict(dict) {
                        let bkey = (tag, dict.len() as u32, dict_key_set_hash(dict));
                        *bucket_counts.entry(bkey).or_insert(0) += 1;
                        raw_candidates.push((id, obj, bkey));
                    }
                }
                Object::Array(arr) => {
                    let bkey = (11u8, arr.len() as u32, array_shape_hash(arr));
                    *bucket_counts.entry(bkey).or_insert(0) += 1;
                    raw_candidates.push((id, obj, bkey));
                }
                _ => {}
            }
        }

        let safe_candidates: Vec<(ObjectId, &Object)> = raw_candidates
            .into_iter()
            .filter(|&(_, _, bkey)| bucket_counts.get(&bkey).copied().unwrap_or(0) >= 2)
            .map(|(id, obj, _)| (id, obj))
            .collect();

        if safe_candidates.len() >= 2 {
            let mut dict_table: ExactHashTable<(ObjectId, &Dictionary)> =
                ExactHashTable::with_capacity(safe_candidates.len());
            let mut array_table: ExactHashTable<(ObjectId, &[Object])> =
                ExactHashTable::with_capacity(16);
            let mut new_merges: Vec<(ObjectId, ObjectId)> = Vec::new();
            let mut referring: Vec<(ObjectId, &Object, u64)> = Vec::new();

            // Round 0: hash all structurally non-unique candidates once
            for &(id, obj) in &safe_candidates {
                match obj {
                    Object::Dictionary(dict) => {
                        let (h, has_ref) = hash_dict_u64(dict, &remap, false);
                        let canon = dict_table.find_or_insert(h, (id, dict), |(_, cd)| {
                            dicts_eq_resolved(dict, cd, &remap, false)
                        });
                        if let Some((canonical_id, _)) = canon {
                            new_merges.push((id, canonical_id));
                            stats.merged_dicts += 1;
                        } else if has_ref {
                            referring.push((id, obj, h));
                        }
                    }
                    Object::Array(arr) => {
                        let (h, has_ref) = hash_array_u64(arr, &remap);
                        let canon =
                            array_table.find_or_insert(h, (id, arr.as_slice()), |(_, ca)| {
                                arrays_eq_resolved(arr, ca, &remap)
                            });
                        if let Some((canonical_id, _)) = canon {
                            new_merges.push((id, canonical_id));
                            stats.merged_dicts += 1;
                        } else if has_ref {
                            referring.push((id, obj, h));
                        }
                    }
                    _ => {}
                }
            }

            if !new_merges.is_empty() && referring.len() >= 2 {
                let mut dirty = DirtySet::from_remap(&remap);
                for &(old_id, canon_id) in &new_merges {
                    remap.insert(old_id, canon_id);
                }
                dirty.reset_with(&new_merges);

                for _round in 1..MAX_DICT_ROUNDS {
                    let mut any_dirty = false;
                    for &mut (id, obj, ref mut cached_h) in &mut referring {
                        if remap.is_remapped(id) {
                            continue;
                        }
                        if obj_refs_hit_dirty(obj, &remap, &dirty) {
                            any_dirty = true;
                            *cached_h = match obj {
                                Object::Dictionary(d) => hash_dict_u64(d, &remap, false).0,
                                Object::Array(a) => hash_array_u64(a, &remap).0,
                                _ => *cached_h,
                            };
                        }
                    }
                    if !any_dirty {
                        break;
                    }

                    dict_table.clear();
                    array_table.clear();
                    new_merges.clear();

                    for &(id, obj, h) in &referring {
                        if remap.is_remapped(id) {
                            continue;
                        }
                        match obj {
                            Object::Dictionary(dict) => {
                                let canon = dict_table.find_or_insert(h, (id, dict), |(_, cd)| {
                                    dicts_eq_resolved(dict, cd, &remap, false)
                                });
                                if let Some((canonical_id, _)) = canon {
                                    new_merges.push((id, canonical_id));
                                    stats.merged_dicts += 1;
                                }
                            }
                            Object::Array(arr) => {
                                let canon =
                                    array_table.find_or_insert(h, (id, arr.as_slice()), |(_, ca)| {
                                        arrays_eq_resolved(arr, ca, &remap)
                                    });
                                if let Some((canonical_id, _)) = canon {
                                    new_merges.push((id, canonical_id));
                                    stats.merged_dicts += 1;
                                }
                            }
                            _ => {}
                        }
                    }

                    if new_merges.is_empty() {
                        break;
                    }
                    for &(old_id, canon_id) in &new_merges {
                        remap.insert(old_id, canon_id);
                    }
                    dirty.reset_with(&new_merges);
                }
            } else if !new_merges.is_empty() {
                for &(old_id, canon_id) in &new_merges {
                    remap.insert(old_id, canon_id);
                }
            }
        }
    }

    if remap.is_empty() {
        return stats;
    }

    // Single final O(N) pass: rewrite trailer & all live objects while dropping duplicates!
    rewrite_dict_refs(&mut doc.trailer, &remap);
    doc.objects.retain(|&id, obj| {
        if remap.is_remapped(id) {
            false
        } else {
            rewrite_obj_refs(obj, &remap);
            true
        }
    });

    stats
}

/// O(1) edge+middle fingerprint for same-length stream pre-filtering.
#[inline]
fn stream_edge_fp(content: &[u8]) -> u64 {
    let len = content.len();
    if len >= 16 {
        let a = u64::from_le_bytes(content[..8].try_into().unwrap());
        let mid = len / 2 - 4;
        let m = u64::from_le_bytes(content[mid..mid + 8].try_into().unwrap());
        let z = u64::from_le_bytes(content[len - 8..].try_into().unwrap());
        mix64(a ^ m.rotate_left(21) ^ z.rotate_left(43))
    } else {
        mix64(hash_bytes_fast(0x1234_5678_9abc_def0, content))
    }
}

/// Classifies purely immutable, shareable PDF dictionaries into a structural type tag `1..=10`,
/// or `None` if the dictionary's object identity has semantic meaning (Page, Pages, Catalog,
/// Annot, StructElem, Outline, Field, OCG).
fn classify_safe_dedup_dict(dict: &Dictionary) -> Option<u8> {
    if dict.is_empty() {
        return None;
    }

    // Fast path: check `/Type` first (rejects 6,000+ /Annot & /Page dicts in 1 lookup!)
    match dict.get(b"Type").ok().and_then(|o| o.as_name().ok()) {
        Some(b"Action") => (!has_tree_identity_keys(dict, false)).then_some(1),
        Some(b"ExtGState") => (!has_tree_identity_keys(dict, true)).then_some(2),
        Some(b"FontDescriptor") => (!has_tree_identity_keys(dict, true)).then_some(3),
        Some(b"Encoding") => (!has_tree_identity_keys(dict, true)).then_some(4),
        Some(b"Halftone") => (!has_tree_identity_keys(dict, true)).then_some(5),
        Some(b"Font") => (!has_tree_identity_keys(dict, true)).then_some(6),
        Some(_) => None,
        None => classify_safe_anonymous_dict(dict),
    }
}

#[inline]
fn has_tree_identity_keys(dict: &Dictionary, forbid_next: bool) -> bool {
    for (k, _) in dict.iter() {
        match k.as_slice() {
            b"Parent" | b"Kids" | b"Prev" | b"P" | b"Annots" => return true,
            b"Next" if forbid_next => return true,
            _ => {}
        }
    }
    false
}

/// Classifies untyped (anonymous) immutable dictionaries in a single pass with zero hash lookups:
/// - `7`: Anonymous `/Resources` dicts
/// - `8`: Anonymous `/ExtGState` dicts (ISO 32000-1 Table 58 makes `/Type /ExtGState` optional)
/// - `9`: Anonymous `/CIDSystemInfo` dicts (`Registry`, `Ordering`, `Supplement`)
/// - `10`: Anonymous `/Action` dicts (ISO 32000-1 Table 193 makes `/Type /Action` optional)
fn classify_safe_anonymous_dict(dict: &Dictionary) -> Option<u8> {
    let mut all_resources = true;
    let mut all_gstate = true;
    let mut has_strong_gstate = false;
    let mut all_cidsys = true;
    let mut has_registry = false;
    let mut has_ordering = false;
    let mut is_anon_action = false;
    let mut has_next = false;

    for (k, v) in dict.iter() {
        let kb = k.as_slice();
        match kb {
            b"Parent"
            | b"Kids"
            | b"Prev"
            | b"P"
            | b"Annots"
            | b"Contents"
            | b"StructParents"
            | b"First"
            | b"Last"
            | b"Title" => return None,
            b"Next" => {
                has_next = true;
                all_resources = false;
                all_gstate = false;
                all_cidsys = false;
            }
            _ => {
                if all_resources
                    && !matches!(
                        kb,
                        b"Font"
                            | b"XObject"
                            | b"ExtGState"
                            | b"ColorSpace"
                            | b"Pattern"
                            | b"Shading"
                            | b"ProcSet"
                            | b"Properties"
                    )
                {
                    all_resources = false;
                }

                if all_gstate {
                    match kb {
                        b"BM" | b"ca" | b"CA" | b"LW" | b"LC" | b"LJ" | b"ML" | b"SA"
                        | b"OP" | b"op" | b"OPM" | b"AIS" | b"TK" | b"FL" | b"RI"
                        | b"SM" | b"UseBlackPtComp" => {
                            has_strong_gstate = true;
                        }
                        b"D" | b"Font" | b"BG" | b"BG2" | b"UCR" | b"UCR2" | b"TR"
                        | b"TR2" | b"HT" | b"SMask" => {}
                        _ => all_gstate = false,
                    }
                }

                if all_cidsys {
                    match kb {
                        b"Registry" => has_registry = true,
                        b"Ordering" => has_ordering = true,
                        b"Supplement" => {}
                        _ => all_cidsys = false,
                    }
                }

                if kb == b"S" {
                    if let Object::Name(s) = v {
                        if matches!(
                            s.as_slice(),
                            b"GoTo"
                                | b"GoToR"
                                | b"GoToE"
                                | b"Launch"
                                | b"Thread"
                                | b"URI"
                                | b"Sound"
                                | b"Movie"
                                | b"Hide"
                                | b"Named"
                                | b"SubmitForm"
                                | b"ResetForm"
                                | b"ImportData"
                                | b"JavaScript"
                                | b"SetOCGState"
                                | b"Rendition"
                                | b"Trans"
                                | b"GoTo3DView"
                        ) {
                            is_anon_action = true;
                        }
                    }
                }
            }
        }
    }

    if is_anon_action {
        return Some(10);
    }
    if has_next {
        return None;
    }
    if all_resources {
        Some(7)
    } else if all_gstate && has_strong_gstate {
        Some(8)
    } else if all_cidsys && has_registry && has_ordering {
        Some(9)
    } else {
        None
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_bytes_fast(mut h: u64, b: &[u8]) -> u64 {
    h ^= b.len() as u64;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ w).wrapping_mul(0x9e3779b97f4a7c15);
    }
    for &x in chunks.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x100000001b3);
    }
    h
}

/// Order-independent key-set fingerprint for structural pre-bucketing (invariant under ref remaps).
#[inline]
fn dict_key_set_hash(dict: &Dictionary) -> u64 {
    let mut acc: u64 = 0;
    for (k, v) in dict.iter() {
        let vtag: u64 = match v {
            Object::Null => 1,
            Object::Boolean(_) => 2,
            Object::Integer(_) => 3,
            Object::Real(_) => 4,
            Object::Name(_) => 5,
            Object::String(_, _) => 6,
            Object::Array(a) => 7 ^ ((a.len() as u64) << 8),
            Object::Dictionary(d) => 8 ^ ((d.len() as u64) << 8),
            Object::Reference(_) => 9,
            Object::Stream(_) => 10,
        };
        let kh = hash_bytes_fast(0xcbf29ce484222325, k);
        acc = acc.wrapping_add(mix64(kh ^ vtag.rotate_left(17)));
    }
    acc
}

/// Element-variant shape fingerprint for array pre-bucketing (invariant under ref remaps).
#[inline]
fn array_shape_hash(arr: &[Object]) -> u64 {
    let mut h: u64 = 0x243f6a8885a308d3u64 ^ (arr.len() as u64);
    for item in arr.iter().take(16) {
        let tag: u64 = match item {
            Object::Null => 1,
            Object::Boolean(_) => 2,
            Object::Integer(_) => 3,
            Object::Real(_) => 4,
            Object::Name(_) => 5,
            Object::String(_, _) => 6,
            Object::Array(_) => 7,
            Object::Dictionary(_) => 8,
            Object::Reference(_) => 9,
            Object::Stream(_) => 10,
        };
        h = (h.rotate_left(7) ^ tag).wrapping_mul(0x9e3779b97f4a7c15);
    }
    h
}

/// Order-independent 64-bit structural hash of a PDF dictionary (zero key sorting, zero heap allocs).
/// Returns `(hash, contains_any_reference)`.
fn hash_dict_u64(dict: &Dictionary, remap: &CumulativeRemap, skip_length: bool) -> (u64, bool) {
    let mut acc: u64 = 0x517cc1b727220a95u64;
    let mut count: u64 = 0;
    let mut has_ref = false;
    for (k, v) in dict.iter() {
        if skip_length && k.as_slice() == b"Length" {
            continue;
        }
        let kh = hash_bytes_fast(0xcbf29ce484222325, k);
        let (vh, vr) = hash_obj_u64(v, remap);
        has_ref |= vr;
        // Commutative sum of per-entry hashes -> identical regardless of dict insertion order!
        acc = acc.wrapping_add(mix64(kh ^ vh.rotate_left(23)));
        count += 1;
    }
    (mix64(acc ^ count.wrapping_mul(0x9e3779b97f4a7c15)), has_ref)
}

#[inline]
fn hash_array_u64(arr: &[Object], remap: &CumulativeRemap) -> (u64, bool) {
    let mut h: u64 = 0x243f6a8885a308d3u64 ^ (arr.len() as u64);
    let mut has_ref = false;
    for item in arr {
        let (vh, vr) = hash_obj_u64(item, remap);
        has_ref |= vr;
        h = (h.rotate_left(13) ^ vh).wrapping_mul(0x9e3779b97f4a7c15);
    }
    (mix64(h), has_ref)
}

fn hash_obj_u64(obj: &Object, remap: &CumulativeRemap) -> (u64, bool) {
    match obj {
        Object::Null => (0x1111_2222_3333_4444, false),
        Object::Boolean(b) => (
            if *b {
                0x5555_6666_7777_8889
            } else {
                0x5555_6666_7777_8888
            },
            false,
        ),
        Object::Integer(i) => (mix64((*i as u64) ^ 0x9999_aaaa_bbbb_cccc), false),
        Object::Real(f) => {
            let bits = if *f == 0.0 { 0u32 } else { f.to_bits() };
            (mix64((bits as u64) ^ 0xdddd_eeee_ffff_0001), false)
        }
        Object::Name(n) => (mix64(hash_bytes_fast(0x1234_5678_9abc_def0, n)), false),
        Object::String(s, fmt) => {
            let tag = match fmt {
                StringFormat::Literal => 0x2222_4444_6666_8888u64,
                StringFormat::Hexadecimal => 0x3333_5555_7777_9999u64,
            };
            (mix64(hash_bytes_fast(tag, s)), false)
        }
        Object::Array(a) => hash_array_u64(a, remap),
        Object::Dictionary(d) => hash_dict_u64(d, remap, false),
        Object::Reference(orig_id) => {
            let (n, g) = remap.resolve(*orig_id);
            (
                mix64(((n as u64) << 16) ^ (g as u64) ^ 0xfeed_face_cafe_babe),
                true,
            )
        }
        Object::Stream(_) => (0xdead_beef_0000_0001, false),
    }
}

/// Returns true iff any `Object::Reference` inside `obj` resolves through a node in `dirty`.
fn obj_refs_hit_dirty(obj: &Object, remap: &CumulativeRemap, dirty: &DirtySet) -> bool {
    match obj {
        Object::Reference(id) => remap.chain_hits_dirty(*id, dirty),
        Object::Array(arr) => arr.iter().any(|item| obj_refs_hit_dirty(item, remap, dirty)),
        Object::Dictionary(d) => d.iter().any(|(_, v)| obj_refs_hit_dirty(v, remap, dirty)),
        _ => false,
    }
}

/// Exact canonical dictionary equality with on-the-fly reference resolution (zero collision risk).
fn dicts_eq_resolved(
    a: &Dictionary,
    b: &Dictionary,
    remap: &CumulativeRemap,
    skip_length: bool,
) -> bool {
    let a_len = if skip_length && a.has(b"Length") {
        a.len() - 1
    } else {
        a.len()
    };
    let b_len = if skip_length && b.has(b"Length") {
        b.len() - 1
    } else {
        b.len()
    };
    if a_len != b_len {
        return false;
    }
    for (k, va) in a.iter() {
        if skip_length && k.as_slice() == b"Length" {
            continue;
        }
        let Ok(vb) = b.get(k) else {
            return false;
        };
        if !objs_eq_resolved(va, vb, remap) {
            return false;
        }
    }
    true
}

#[inline]
fn arrays_eq_resolved(a: &[Object], b: &[Object], remap: &CumulativeRemap) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| objs_eq_resolved(x, y, remap))
}

fn objs_eq_resolved(a: &Object, b: &Object, remap: &CumulativeRemap) -> bool {
    match (a, b) {
        (Object::Null, Object::Null) => true,
        (Object::Boolean(x), Object::Boolean(y)) => x == y,
        (Object::Integer(x), Object::Integer(y)) => x == y,
        (Object::Real(x), Object::Real(y)) => {
            let xb = if *x == 0.0 { 0u32 } else { x.to_bits() };
            let yb = if *y == 0.0 { 0u32 } else { y.to_bits() };
            xb == yb
        }
        (Object::Name(x), Object::Name(y)) => x == y,
        (Object::String(x, fx), Object::String(y, fy)) => fx == fy && x == y,
        (Object::Array(x), Object::Array(y)) => arrays_eq_resolved(x, y, remap),
        (Object::Dictionary(x), Object::Dictionary(y)) => dicts_eq_resolved(x, y, remap, false),
        (Object::Reference(x), Object::Reference(y)) => remap.resolve(*x) == remap.resolve(*y),
        _ => false,
    }
}

/// Canonical BLAKE3 dict hashing used only for large (>16) same-fingerprint stream buckets.
fn hash_dict_blake3(
    dict: &Dictionary,
    remap: &CumulativeRemap,
    hasher: &mut blake3::Hasher,
    skip_length: bool,
) {
    hasher.update(b"DICT{");
    let n = dict.len();
    if n <= 16 {
        let mut stack: [(&[u8], &Object); 16] = [(b"", &Object::Null); 16];
        let mut count = 0usize;
        for (k, v) in dict.iter() {
            if skip_length && k.as_slice() == b"Length" {
                continue;
            }
            stack[count] = (k.as_slice(), v);
            count += 1;
        }
        let entries = &mut stack[..count];
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for &(k, v) in entries.iter() {
            hasher.update(&(k.len() as u32).to_le_bytes());
            hasher.update(k);
            hasher.update(b":");
            hash_obj_blake3(v, remap, hasher);
            hasher.update(b";");
        }
    } else {
        let mut entries: Vec<(&[u8], &Object)> = Vec::with_capacity(n);
        for (k, v) in dict.iter() {
            if skip_length && k.as_slice() == b"Length" {
                continue;
            }
            entries.push((k.as_slice(), v));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (k, v) in entries {
            hasher.update(&(k.len() as u32).to_le_bytes());
            hasher.update(k);
            hasher.update(b":");
            hash_obj_blake3(v, remap, hasher);
            hasher.update(b";");
        }
    }
    hasher.update(b"}");
}

fn hash_obj_blake3(obj: &Object, remap: &CumulativeRemap, hasher: &mut blake3::Hasher) {
    match obj {
        Object::Null => {
            hasher.update(b"N");
        }
        Object::Boolean(b) => {
            hasher.update(if *b { b"B1" } else { b"B0" });
        }
        Object::Integer(i) => {
            hasher.update(b"I");
            hasher.update(&i.to_le_bytes());
        }
        Object::Real(f) => {
            hasher.update(b"R");
            let bits = if *f == 0.0 { 0u32 } else { f.to_bits() };
            hasher.update(&bits.to_le_bytes());
        }
        Object::Name(n) => {
            hasher.update(b"M");
            hasher.update(&(n.len() as u32).to_le_bytes());
            hasher.update(n);
        }
        Object::String(s, fmt) => {
            hasher.update(b"S");
            hasher.update(&[match fmt {
                StringFormat::Literal => 0,
                StringFormat::Hexadecimal => 1,
            }]);
            hasher.update(&(s.len() as u32).to_le_bytes());
            hasher.update(s);
        }
        Object::Array(arr) => {
            hasher.update(b"A[");
            hasher.update(&(arr.len() as u32).to_le_bytes());
            for item in arr {
                hash_obj_blake3(item, remap, hasher);
            }
            hasher.update(b"]");
        }
        Object::Dictionary(d) => hash_dict_blake3(d, remap, hasher, false),
        Object::Reference(orig_id) => {
            let (n, g) = remap.resolve(*orig_id);
            hasher.update(b"P");
            hasher.update(&n.to_le_bytes());
            hasher.update(&g.to_le_bytes());
        }
        Object::Stream(_) => {
            hasher.update(b"X");
        }
    }
}

fn rewrite_obj_refs(obj: &mut Object, remap: &CumulativeRemap) {
    match obj {
        Object::Reference(id) => {
            let resolved = remap.resolve(*id);
            if resolved != *id {
                *id = resolved;
            }
        }
        Object::Array(arr) => {
            for item in arr.iter_mut() {
                rewrite_obj_refs(item, remap);
            }
        }
        Object::Dictionary(dict) => rewrite_dict_refs(dict, remap),
        Object::Stream(stream) => rewrite_dict_refs(&mut stream.dict, remap),
        _ => {}
    }
}

fn rewrite_dict_refs(dict: &mut Dictionary, remap: &CumulativeRemap) {
    for (_, val) in dict.iter_mut() {
        rewrite_obj_refs(val, remap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::{Stream, StringFormat};

    #[test]
    fn multi_round_bottom_up_dedup_converges() {
        let mut doc = Document::with_version("1.5");

        // Two identical ToUnicode streams
        let tu1 = doc.add_object(Stream::new(Dictionary::new(), b"cmap-data".to_vec()));
        let tu2 = doc.add_object(Stream::new(Dictionary::new(), b"cmap-data".to_vec()));

        // Two identical FontDescriptors
        let mut fd1 = Dictionary::new();
        fd1.set("Type", Object::Name(b"FontDescriptor".to_vec()));
        fd1.set("FontName", Object::Name(b"TestFont".to_vec()));
        let fd1_id = doc.add_object(fd1.clone());
        let fd2_id = doc.add_object(fd1);

        // Two Fonts referencing distinct (but identical) FontDescriptors & ToUnicodes
        let mut f1 = Dictionary::new();
        f1.set("Type", Object::Name(b"Font".to_vec()));
        f1.set("FontDescriptor", Object::Reference(fd1_id));
        f1.set("ToUnicode", Object::Reference(tu1));
        let f1_id = doc.add_object(f1);

        let mut f2 = Dictionary::new();
        f2.set("Type", Object::Name(b"Font".to_vec()));
        f2.set("FontDescriptor", Object::Reference(fd2_id));
        f2.set("ToUnicode", Object::Reference(tu2));
        let f2_id = doc.add_object(f2);

        // Two anonymous ExtGState dicts
        let mut gs1 = Dictionary::new();
        gs1.set("BM", Object::Name(b"Normal".to_vec()));
        gs1.set("ca", Object::Integer(1));
        let gs1_id = doc.add_object(gs1.clone());
        let gs2_id = doc.add_object(gs1);

        // Two anonymous /Resources dicts pointing to f1/gs1 vs f2/gs2 (different key insertion order!)
        let mut r1 = Dictionary::new();
        let mut r1_fonts = Dictionary::new();
        r1_fonts.set("F1", Object::Reference(f1_id));
        let mut r1_gs = Dictionary::new();
        r1_gs.set("G1", Object::Reference(gs1_id));
        r1.set("Font", Object::Dictionary(r1_fonts));
        r1.set("ExtGState", Object::Dictionary(r1_gs));
        let r1_id = doc.add_object(r1);

        let mut r2 = Dictionary::new();
        let mut r2_fonts = Dictionary::new();
        r2_fonts.set("F1", Object::Reference(f2_id));
        let mut r2_gs = Dictionary::new();
        r2_gs.set("G1", Object::Reference(gs2_id));
        r2.set("ExtGState", Object::Dictionary(r2_gs));
        r2.set("Font", Object::Dictionary(r2_fonts));
        let r2_id = doc.add_object(r2);

        // Two /Action dicts (with identical URI)
        let mut a1 = Dictionary::new();
        a1.set("Type", Object::Name(b"Action".to_vec()));
        a1.set("S", Object::Name(b"URI".to_vec()));
        a1.set(
            "URI",
            Object::String(b"https://example.com".to_vec(), StringFormat::Literal),
        );
        let a1_id = doc.add_object(a1.clone());
        let a2_id = doc.add_object(a1);

        // Two identical indirect ColorSpace arrays
        let cs1 = doc.add_object(Object::Array(vec![
            Object::Name(b"ICCBased".to_vec()),
            Object::Reference(tu1),
        ]));
        let cs2 = doc.add_object(Object::Array(vec![
            Object::Name(b"ICCBased".to_vec()),
            Object::Reference(tu2),
        ]));

        // Keep refs alive from a Page-like root dict
        let mut root = Dictionary::new();
        root.set("Type", Object::Name(b"Catalog".to_vec()));
        root.set("R1", Object::Reference(r1_id));
        root.set("R2", Object::Reference(r2_id));
        root.set("A1", Object::Reference(a1_id));
        root.set("A2", Object::Reference(a2_id));
        root.set("CS1", Object::Reference(cs1));
        root.set("CS2", Object::Reference(cs2));
        let root_id = doc.add_object(root);
        doc.trailer.set("Root", Object::Reference(root_id));

        let stats = deduplicate_objects(&mut doc);
        assert_eq!(stats.merged_streams, 1);
        assert_eq!(stats.merged_dicts, 6);

        let root_dict = doc.get_object(root_id).unwrap().as_dict().unwrap();
        assert_eq!(root_dict.get(b"R1").unwrap(), root_dict.get(b"R2").unwrap());
        assert_eq!(root_dict.get(b"A1").unwrap(), root_dict.get(b"A2").unwrap());
        assert_eq!(root_dict.get(b"CS1").unwrap(), root_dict.get(b"CS2").unwrap());
    }

    #[test]
    fn exact_hash_table_handles_forced_collisions_and_multi_hop_chains() {
        // Test forced 64-bit collision handling in ExactHashTable
        let mut tbl = ExactHashTable::with_capacity(4);
        assert_eq!(tbl.find_or_insert(42, (1, 0), |_| false), None);
        assert_eq!(tbl.find_or_insert(42, (2, 0), |_| false), None);
        assert_eq!(tbl.find_or_insert(42, (3, 0), |id| id == (2, 0)), Some((2, 0)));
        assert_eq!(tbl.find_or_insert(42, (4, 0), |id| id == (1, 0)), Some((1, 0)));

        // Test 3-level deep transitive merge: Action -> Next -> Next
        let mut doc = Document::with_version("1.5");
        let mut leaf = Dictionary::new();
        leaf.set("Type", Object::Name(b"Action".to_vec()));
        leaf.set("S", Object::Name(b"URI".to_vec()));
        leaf.set("URI", Object::String(b"https://a.test".to_vec(), StringFormat::Literal));
        let l1 = doc.add_object(leaf.clone());
        let l2 = doc.add_object(leaf);

        let mut mid1 = Dictionary::new();
        mid1.set("Type", Object::Name(b"Action".to_vec()));
        mid1.set("S", Object::Name(b"Named".to_vec()));
        mid1.set("Next", Object::Reference(l1));
        let m1 = doc.add_object(mid1);

        let mut mid2 = Dictionary::new();
        mid2.set("Type", Object::Name(b"Action".to_vec()));
        mid2.set("S", Object::Name(b"Named".to_vec()));
        mid2.set("Next", Object::Reference(l2));
        let m2 = doc.add_object(mid2);

        let mut top1 = Dictionary::new();
        top1.set("Type", Object::Name(b"Action".to_vec()));
        top1.set("S", Object::Name(b"GoTo".to_vec()));
        top1.set("Next", Object::Reference(m1));
        let t1 = doc.add_object(top1);

        let mut top2 = Dictionary::new();
        top2.set("Type", Object::Name(b"Action".to_vec()));
        top2.set("S", Object::Name(b"GoTo".to_vec()));
        top2.set("Next", Object::Reference(m2));
        let t2 = doc.add_object(top2);

        let mut root = Dictionary::new();
        root.set("Type", Object::Name(b"Catalog".to_vec()));
        root.set("T1", Object::Reference(t1));
        root.set("T2", Object::Reference(t2));
        let root_id = doc.add_object(root);
        doc.trailer.set("Root", Object::Reference(root_id));

        let stats = deduplicate_objects(&mut doc);
        assert_eq!(stats.merged_dicts, 3);
        let root_dict = doc.get_object(root_id).unwrap().as_dict().unwrap();
        assert_eq!(root_dict.get(b"T1").unwrap(), root_dict.get(b"T2").unwrap());
    }
}
