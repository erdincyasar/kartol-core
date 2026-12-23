//! KARTOL-CC v2.4 KRTLCHK2 — atomik checkpoint v2 formatı testleri:
//! roundtrip + hız, bozulma koruması ve `KRTLCHK1` geriye dönük uyumluluğu.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kartol_core::action::basal_ganglia::{ActionCore, ActionSelection};
use kartol_core::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE, REGION_SENSORY};
use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY};
use kartol_core::cognition::contingency::{ActionKind, ContingencyTracker, SensoryLexicon};
use kartol_core::cognition::epistemic_bridge::{FeatureChunker, RuleTable, SynapticTagRing};
use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::persistence::{
    load_checkpoint_v2, save_checkpoint_atomic, save_checkpoint_v2_atomic, CheckpointError,
    CheckpointState, CognitiveStateMut, CognitiveStateRef,
};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kartol_p5_{}_{}_{}",
        tag,
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("geçici test dizini oluşturulamadı");
    dir
}

/// Değiştirilmiş (default dışı) çekirdek durumu kurar.
fn build_core() -> (NeuronArena, SynapseSlabAllocator, NeuromodulatorBus, EpisodicBuffer, u32, u32) {
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(256);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));

    let n0 = arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    let n1 = arena.spawn_neuron(REGION_ASSOCIATIVE, true, true).unwrap();
    arena.v[n0 as usize] = 0.75;
    arena.theta[n1 as usize] = 1.45;
    arena.spike_count[n1 as usize] = 42;

    let _s0 = slabs.add_synapse(n0, n1, 7.25, 2_500).unwrap();
    let _s1 = slabs.add_synapse(n1, n0, 3.50, 1_500).unwrap();
    slabs.eligibility[1] = 0.35;

    bus.dopamine = 0.85;
    bus.noradrenaline = 0.12;
    bus.hawkes_event(123_456);

    let mut tr = EpisodicTrace::new(500_000, 0.9);
    tr.push_node(n0);
    tr.push_node(n1);
    dmn.push(tr);

    (arena, slabs, bus, dmn, n0, n1)
}

/// Değiştirilmiş (default dışı) altı bilişsel yapıyı kurar.
fn build_cog() -> (ContingencyTracker, SensoryLexicon, FeatureChunker, RuleTable, SynapticTagRing, ActionSelection) {
    let mut contingency = ContingencyTracker::new();
    contingency.record_action(ActionKind::SelfWrite, 123_456);

    let mut lexicon = SensoryLexicon::new();
    lexicon.bind(0, b"camera", 0x0000_0002, 500_000);
    lexicon.bind(7, b"mic", 0x0000_0010, 600_000);

    let mut chunker = FeatureChunker::new();
    let _ = chunker.observe_sensory_spike(3, 1_000, 5_000, 4);
    let _ = chunker.observe_sensory_spike(3, 2_000, 5_000, 4);

    let mut rules = RuleTable::new();
    let _ = rules.record_outcome(1, 2, true, 3_000);

    let mut tags = SynapticTagRing::new();
    let _ = tags.tag_episode(4_000, ActionCore::N_OBSERVE, [0.1, 0.2, 0.3, 0.4], &[0, 1], None);

    let mut action_selection = ActionSelection::default();
    action_selection.d1_weights[0] = 1.75;
    action_selection.last_choice = Some(ActionCore::N_EXPLORE);

    (
        contingency,
        lexicon,
        chunker,
        rules,
        tags,
        action_selection,
    )
}

/// Altı bilişsel yapıyı ikili kodlayıp bayt dizisi döndürür (karşılaştırma için).
fn encode_cog(
    contingency: &ContingencyTracker,
    lexicon: &SensoryLexicon,
    chunker: &FeatureChunker,
    rules: &RuleTable,
    tags: &SynapticTagRing,
    action_selection: &ActionSelection,
) -> Vec<u8> {
    let mut buf = Vec::new();
    contingency.encode_binary(&mut buf);
    lexicon.encode_binary(&mut buf);
    chunker.encode_binary(&mut buf);
    rules.encode_binary(&mut buf);
    tags.encode_binary(&mut buf);
    action_selection.encode_binary(&mut buf);
    buf
}

#[test]
fn test_krtlchk2_roundtrip_and_speed() {
    let dir = make_temp_dir("roundtrip");
    let chk_path = dir.join("core_v2.chk");
    let tmp_path = dir.join("core_v2.chk.tmp");

    let (arena, slabs, bus, dmn, n0, n1) = build_core();
    let (contingency, lexicon, chunker, rules, tags, action_selection) = build_cog();
    let saved_t = 9_876_543u64;
    let cog_ref = CognitiveStateRef {
        contingency: &contingency,
        lexicon: &lexicon,
        chunker: &chunker,
        rules: &rules,
        tags: &tags,
        action_selection: &action_selection,
    };
    let expected_cog = encode_cog(
        &contingency, &lexicon, &chunker, &rules, &tags, &action_selection,
    );

    save_checkpoint_v2_atomic(&chk_path, saved_t, &arena, &slabs, &bus, &dmn, cog_ref)
        .expect("v2 checkpoint kaydedilemedi");
    assert!(
        !tmp_path.exists(),
        "atomik yazım sonrası .tmp dosyası kalmamalı"
    );

    // Taze örnekler yükleme hedefi.
    let mut arena2 = NeuronArena::new(512);
    let mut slabs2 = SynapseSlabAllocator::new(256);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let (mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2) =
        (ContingencyTracker::new(), SensoryLexicon::new(), FeatureChunker::new(), RuleTable::new(), SynapticTagRing::new(), ActionSelection::default());

    let start = Instant::now();
    let loaded_t = load_checkpoint_v2(
        &chk_path,
        &mut arena2,
        &mut slabs2,
        &mut bus2,
        &mut dmn2,
        CognitiveStateMut {
            contingency: &mut c2,
            lexicon: &mut l2,
            chunker: &mut ch2,
            rules: &mut r2,
            tags: &mut t2,
            action_selection: &mut a2,
        },
    )
    .expect("v2 checkpoint yüklenemedi");
    let elapsed = start.elapsed();

    assert_eq!(loaded_t, saved_t);
    assert!(
        elapsed < Duration::from_millis(1000),
        "v2 yükleme süresi 1000 ms eşiğini aştı: {:?}",
        elapsed
    );
    println!("test_krtlchk2_roundtrip_and_speed: yükleme süresi = {:?}", elapsed);

    // Çekirdek durum geri geldi mi?
    assert_eq!(arena2.v[n0 as usize], 0.75);
    assert_eq!(arena2.theta[n1 as usize], 1.45);
    assert_eq!(arena2.spike_count[n1 as usize], 42);
    assert_eq!(slabs2.weights[0], 7.25);
    assert_eq!(slabs2.eligibility[1], 0.35);
    assert_eq!(bus2.dopamine, 0.85);
    assert_eq!(dmn2.len(), 1);

    // Altı bilişsel yapı geri geldi mi?
    let loaded_cog = encode_cog(&c2, &l2, &ch2, &r2, &t2, &a2);
    assert_eq!(loaded_cog, expected_cog, "bilişsel yapı roundtrip'i başarısız");
}

#[test]
fn test_krtlchk2_corruption_guard() {
    let dir = make_temp_dir("corruption");
    let chk_path = dir.join("core_v2.chk");

    let (arena, slabs, bus, dmn, _n0, _n1) = build_core();
    let (contingency, lexicon, chunker, rules, tags, action_selection) = build_cog();
    save_checkpoint_v2_atomic(
        &chk_path,
        1_000,
        &arena,
        &slabs,
        &bus,
        &dmn,
        CognitiveStateRef {
            contingency: &contingency,
            lexicon: &lexicon,
            chunker: &chunker,
            rules: &rules,
            tags: &tags,
            action_selection: &action_selection,
        },
    )
    .expect("v2 checkpoint kaydedilemedi");

    // Payload'dan 1 baytı flip et.
    let mut data = fs::read(&chk_path).expect("checkpoint okunamadı");
    let flip_at = 36 + 100; // HEADER_SIZE + 100
    data[flip_at] ^= 0xFF;
    fs::write(&chk_path, &data).expect("bozuk checkpoint yazılamadı");

    let mut arena2 = NeuronArena::new(512);
    let mut slabs2 = SynapseSlabAllocator::new(256);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let (mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2) =
        (ContingencyTracker::new(), SensoryLexicon::new(), FeatureChunker::new(), RuleTable::new(), SynapticTagRing::new(), ActionSelection::default());

    let res = load_checkpoint_v2(
        &chk_path,
        &mut arena2,
        &mut slabs2,
        &mut bus2,
        &mut dmn2,
        CognitiveStateMut {
            contingency: &mut c2,
            lexicon: &mut l2,
            chunker: &mut ch2,
            rules: &mut r2,
            tags: &mut t2,
            action_selection: &mut a2,
        },
    );
    assert!(
        matches!(res, Err(CheckpointError::ChecksumMismatch { .. })),
        "checksum bozulması yakalanmalıydı, sonuç: {:?}",
        res
    );

    // Hedef struct'lara dokunulmadı mı?
    assert_eq!(arena2.v[0], 0.0);
    assert_eq!(bus2.dopamine, 0.0);
    assert_eq!(dmn2.len(), 0);
    let default_cog = encode_cog(
        &ContingencyTracker::new(),
        &SensoryLexicon::new(),
        &FeatureChunker::new(),
        &RuleTable::new(),
        &SynapticTagRing::new(),
        &ActionSelection::default(),
    );
    let loaded_cog = encode_cog(&c2, &l2, &ch2, &r2, &t2, &a2);
    assert_eq!(loaded_cog, default_cog, "bilişsel struct'lar bozulmamalı");
}

#[test]
fn test_krtlchk2_loads_legacy_v1_cleanly() {
    let dir = make_temp_dir("legacy_v1");
    let chk_path = dir.join("core_v1.chk");

    let (arena, slabs, bus, dmn, n0, n1) = build_core();
    let saved_t = 7_777_777u64;
    save_checkpoint_atomic(
        &chk_path,
        &CheckpointState {
            t_us: saved_t,
            arena: &arena,
            slabs: &slabs,
            bus: &bus,
            dmn: &dmn,
        },
    )
    .expect("v1 checkpoint kaydedilemedi");

    let mut arena2 = NeuronArena::new(512);
    let mut slabs2 = SynapseSlabAllocator::new(256);
    let mut bus2 = NeuromodulatorBus::default();
    let mut dmn2 = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let (mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2) =
        (ContingencyTracker::new(), SensoryLexicon::new(), FeatureChunker::new(), RuleTable::new(), SynapticTagRing::new(), ActionSelection::default());

    let loaded_t = load_checkpoint_v2(
        &chk_path,
        &mut arena2,
        &mut slabs2,
        &mut bus2,
        &mut dmn2,
        CognitiveStateMut {
            contingency: &mut c2,
            lexicon: &mut l2,
            chunker: &mut ch2,
            rules: &mut r2,
            tags: &mut t2,
            action_selection: &mut a2,
        },
    )
    .expect("v1 checkpoint v2 yükleyici ile yüklenemedi");
    assert_eq!(loaded_t, saved_t);

    // Çekirdek durum geri geldi.
    assert_eq!(arena2.v[n0 as usize], 0.75);
    assert_eq!(arena2.spike_count[n1 as usize], 42);
    assert_eq!(bus2.dopamine, 0.85);
    assert_eq!(dmn2.len(), 1);

    // Bilişsel alanlara dokunulmadı (default kaldı).
    let default_cog = encode_cog(
        &ContingencyTracker::new(),
        &SensoryLexicon::new(),
        &FeatureChunker::new(),
        &RuleTable::new(),
        &SynapticTagRing::new(),
        &ActionSelection::default(),
    );
    let loaded_cog = encode_cog(&c2, &l2, &ch2, &r2, &t2, &a2);
    assert_eq!(loaded_cog, default_cog, "v1 yüklemesi cog'a dokunmamalı");
}

fn extract_json_number(line: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\":", key);
    let idx = line.find(&needle)? + needle.len();
    let rest = &line[idx..];
    let end = rest
        .find(|c: char| c == ',' || c == '}')
        .unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

/// Daemon yaşam döngüsü: `--checkpoint` ile üretilen `KRTLCHK2` dosyası Faz 4
/// bilişsel durumunu korur ve `--resume` ile monoton devam eder.
#[test]
fn test_daemon_krtlchk2_resume_preserves_cognition() {
    let dir = make_temp_dir("daemon_v2");
    let chk_path = dir.join("daemon_v2.chk");
    let bin = env!("CARGO_BIN_EXE_kartol-daemon");

    // 1. Çalıştırma: --checkpoint ile 2 sn çalış, çalışma sırasında dosya olayı üret.
    let child1 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--duration-secs")
        .arg("2")
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kartol-daemon (run 1) başlatılamadı");

    std::thread::sleep(Duration::from_millis(300));
    for i in 0..8usize {
        let p = dir.join(format!("ev_{}.tmp", i));
        let mut f = File::create(&p).unwrap();
        let _ = f.write_all(b"p5");
    }

    let out1 = child1.wait_with_output().unwrap();
    assert!(
        out1.status.success(),
        "run 1 başarısız: {:?}, stderr: {}",
        out1.status,
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(chk_path.exists(), "kapanışta checkpoint dosyası oluşmadı");

    // 2. İlk 8 bayt Phase 16 Step 1B'den beri KRTLCHK5 olmalı (v2/v3/v4 yükleyicileri de kabul eder).
    let mut head = [0u8; 8];
    File::open(&chk_path)
        .and_then(|mut f| f.read_exact(&mut head))
        .expect("checkpoint başlığı okunamadı");
    assert_eq!(&head, b"KRTLCHK5", "checkpoint v5 sihirli baytları taşımalı");

    // 3. Dosyayı doğrudan yükle (daemon DEFAULT_SYNAPSE_CAPACITY=16384 slab kapasitesiyle açar).
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut bus = NeuromodulatorBus::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let (mut c2, mut l2, mut ch2, mut r2, mut t2, mut a2) = (
        ContingencyTracker::new(),
        SensoryLexicon::new(),
        FeatureChunker::new(),
        RuleTable::new(),
        SynapticTagRing::new(),
        ActionSelection::default(),
    );
    load_checkpoint_v2(
        &chk_path,
        &mut arena,
        &mut slabs,
        &mut bus,
        &mut dmn,
        CognitiveStateMut {
            contingency: &mut c2,
            lexicon: &mut l2,
            chunker: &mut ch2,
            rules: &mut r2,
            tags: &mut t2,
            action_selection: &mut a2,
        },
    ).expect("daemon checkpoint'ı v2 yükleyici ile yüklenemedi");

    // Sıfırdan farklı gözlenmiş/öğrenilmiş kayıt bulunduğunu doğrula.
    let mut loaded_lex = Vec::new();
    l2.encode_binary(&mut loaded_lex);
    let mut default_lex = Vec::new();
    SensoryLexicon::new().encode_binary(&mut default_lex);
    assert_ne!(
        loaded_lex, default_lex,
        "SensoryLexicon'da sıfırdan farklı kayıt bulunamadı"
    );
    let mut loaded_cont = Vec::new();
    c2.encode_binary(&mut loaded_cont);
    let mut default_cont = Vec::new();
    ContingencyTracker::new().encode_binary(&mut default_cont);
    println!(
        "test_daemon_krtlchk2_resume_preserves_cognition: lexicon fark = {}, contingency fark = {}",
        loaded_lex != default_lex,
        loaded_cont != default_cont
    );

    // 4. Aynı checkpoint ile --resume: exit 0 ve t_ms monoton devam.
    let out2 = Command::new(bin)
        .arg("--watch")
        .arg(&dir)
        .arg("--checkpoint")
        .arg(&chk_path)
        .arg("--resume")
        .arg("--duration-secs")
        .arg("1")
        .arg("--report-ms")
        .arg("500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("kartol-daemon (run 2 --resume) başlatılamadı");

    let _ = fs::remove_dir_all(&dir);

    assert!(
        out2.status.success(),
        "run 2 (--resume) başarısız: {:?}, stderr: {}",
        out2.status,
        String::from_utf8_lossy(&out2.stderr)
    );

    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    let last_t1 = stdout1
        .lines()
        .filter_map(|l| extract_json_number(l, "t_ms"))
        .last()
        .expect("run 1 JSONL t_ms bulunamadı");
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let first_t2 = stdout2
        .lines()
        .filter_map(|l| extract_json_number(l, "t_ms"))
        .next()
        .expect("run 2 JSONL t_ms bulunamadı");
    assert!(
        first_t2 > last_t1,
        "t_ms monoton devam etmeliydi: run1 son = {}, run2 ilk = {}",
        last_t1,
        first_t2
    );
    println!(
        "test_daemon_krtlchk2_resume_preserves_cognition: run1 son t_ms = {}, run2 ilk t_ms = {}",
        last_t1, first_t2
    );
}