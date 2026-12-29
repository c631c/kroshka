use super::*;

fn atom(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
    [&((data.len() + 8) as u32).to_be_bytes()[..], name, data].concat()
}

// Minimal ISO movie headers, no dependency on an installed platform codec.
fn fixture() -> Vec<u8> {
    let mut mvhd = [0; 20];
    mvhd[12..16].copy_from_slice(&1000_u32.to_be_bytes());
    let mut tkhd = [0; 84];
    tkhd[20..24].copy_from_slice(&3000_u32.to_be_bytes());
    tkhd[44..48].copy_from_slice(&65536_u32.to_be_bytes()); // quarter turn
    tkhd[76..80].copy_from_slice(&(1920_u32 << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&(1080_u32 << 16).to_be_bytes());
    let media = atom(b"mdia", &atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"));
    let track = atom(b"trak", &[atom(b"tkhd", &tkhd), media].concat());
    let moov = atom(b"moov", &[atom(b"mvhd", &mvhd), track].concat());
    [moov, atom(b"free", &[0; 64]), atom(b"mdat", &[1; 4096])].concat()
}

#[test]
fn lossless_removes_only_terminal_padding_and_never_clobbers() {
    let dir = WorkDir::create(&std::env::temp_dir()).unwrap();
    let input = dir.0.join("клип.MOV");
    let output = dir.0.join("out.mov");
    let original = fixture();
    let padded = [
        original.clone(),
        atom(b"free", &[0; 999]),
        atom(b"free", &[]),
    ]
    .concat();
    fs::write(&input, &padded).unwrap();
    fs::write(&output, b"previous").unwrap();
    let cancel = AtomicBool::new(false);
    let run = |unique| compress_video(&input, &output, Mode::Lossless, unique, &cancel, |_| {});
    assert!(run(false).is_err());
    let report = run(true).unwrap();
    assert_eq!(report.seconds, 3.0);
    let path = report.output.unwrap();
    assert_eq!(path, dir.0.join("out_2.mov"));
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(fs::read(&input).unwrap(), padded);
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let movie = Movie::inspect(&path).unwrap();
    assert_eq!((movie.width, movie.height), (1080, 1920));
    assert_eq!(
        Budget::plan(&movie, 5_000_000, Mode::Compact).dimensions(&movie),
        (720, 1280)
    );
    assert!(
        compress_video(&path, &output, Mode::Lossless, true, &cancel, |_| {})
            .unwrap()
            .output
            .is_none()
    );
}

#[test]
fn cancelled_copy_cleanup_and_bad_inputs() {
    let dir = WorkDir::create(&std::env::temp_dir()).unwrap();
    let input = dir.0.join("clip.m4v");
    let out = dir.0.join("new.m4v");
    fs::write(&input, [fixture(), atom(b"free", &[0; 99])].concat()).unwrap();
    let cancel = AtomicBool::new(false);
    let result = compress_video(&input, &out, Mode::Lossless, false, &cancel, |_| {
        cancel.store(true, Ordering::Relaxed)
    });
    assert!(result.unwrap_err().to_string().contains("cancelled"));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    for invalid in [
        vec![],
        b"not a movie".to_vec(),
        fixture()[..250].to_vec(),
        [
            fixture(),
            b"\0\0\0\x01free".to_vec(),
            u64::MAX.to_be_bytes().to_vec(),
        ]
        .concat(),
    ] {
        fs::write(&input, invalid).unwrap();
        assert!(Movie::inspect(&input).is_err());
    }
}

#[test]
fn verify_track_durations_orientation_and_progress() {
    let sample = || Movie {
        width: 1920,
        height: 1080,
        seconds: 10.0,
        audio: vec![10.0],
        subtitles: 1,
        ..Movie::default()
    };
    let source = sample();
    let mut out = Movie {
        width: 1280,
        height: 720,
        ..sample()
    };
    assert!(source.check_output(&out).is_ok());
    out.audio.clear();
    assert!(source.check_output(&out).is_err());
    for wrong in [
        Movie {
            subtitles: 0,
            ..sample()
        },
        Movie {
            seconds: 9.0,
            ..sample()
        },
        Movie {
            audio: vec![7.0],
            ..sample()
        },
        Movie {
            width: 1080,
            height: 1920,
            ..sample()
        },
    ] {
        assert!(source.check_output(&wrong).is_err());
    }
    assert_eq!(parse_progress("percent=0\npercent=62\n", 10.0), Some(62));
    assert_eq!(
        parse_progress("out_time_us=5500000\nprogress=continue\n", 10.0),
        Some(55)
    );
    assert_eq!(parse_progress("out_time_us=10000000\n", 10.0), Some(99));
}

#[cfg(unix)]
#[test]
fn cancellation_reaps_running_encoder() {
    let dir = WorkDir::create(&std::env::temp_dir()).unwrap();
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "echo out_time_us=5000000; exec sleep 8"]);
    let cancel = AtomicBool::new(false);
    let before = Instant::now();
    let result = run_encoder(
        command,
        &dir,
        &dir.0.join("temp.mp4"),
        1234,
        10.,
        &cancel,
        &mut |pct| {
            assert_eq!(pct, 50);
            cancel.store(true, Ordering::Relaxed);
        },
    );
    assert!(result.unwrap_err().to_string().contains("cancelled"));
    assert!(before.elapsed() < Duration::from_secs(4));
}

#[test]
fn budgets_account_for_sound_timing_and_quality_floor() {
    let mut movie = Movie {
        width: 3420,
        height: 2214,
        seconds: 95.492,
        ..Movie::default()
    };
    let silent = Budget::plan(&movie, 36_548_541, Mode::Compact);
    movie.audio.push(movie.seconds);
    let with_audio = Budget::plan(&movie, 36_548_541, Mode::Compact);
    assert_eq!(silent.video_bps - with_audio.video_bps, 96_000);
    let limit = crate::target_bytes(36_548_541);
    assert!(with_audio.video_bytes(movie.seconds) + 1_222_380 < limit);
    assert!(with_audio.retry(movie.seconds, limit, limit).is_none());
    let retry = with_audio
        .retry(movie.seconds, limit + 500_000, limit)
        .unwrap();
    assert!(retry.video_bps < with_audio.video_bps);
    let tiny = Budget::plan(&movie, 2048, Mode::Balanced);
    assert!(tiny.video_bps >= 200_000);
    assert!(tiny.retry(movie.seconds, 100_000, 500).is_none());
}
