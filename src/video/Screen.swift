import AVFoundation
import Foundation
import VideoToolbox

// Analyze small, time-separated thumbnails. Blank slides alone are not evidence
// of a screen recording. Look for narrow, two-sided contrast peaks as well.
struct ScreenProfile {
    private var previous: [UInt8] = []
    private var flat = 1.0
    private var ink = 0.0
    private var change = 0.0
    private var count = 0

    mutating func observe(_ luma: [UInt8], width: Int) -> Bool {
        guard width >= 3, luma.count >= 3 * width,
              previous.isEmpty || previous.count == luma.count else { return false }
        var uniform = 0, strokes = 0, moved = 0
        for i in width..<(luma.count - width) {
            let v = Int(luma[i])
            let l = Int(luma[i-1]) - v, r = Int(luma[i+1]) - v
            let u = Int(luma[i-width]) - v, d = Int(luma[i+width]) - v
            if abs(l) + abs(r) + abs(u) + abs(d) <= 6 { uniform += 1 }
            if min(l,r) > 28 || max(l,r) < -28 || min(u,d) > 28 || max(u,d) < -28 {
                strokes += 1
            }
            if !previous.isEmpty && abs(Int(previous[i]) - v) > 25 { moved += 1 }
        }
        let n = Double(luma.count - 2 * width)
        flat = min(flat, Double(uniform) / n)
        ink += Double(strokes) / n
        change = max(change, Double(moved) / n)
        previous = luma
        count += 1
        return flat >= 0.70 && change <= 0.18
    }

    func bitrate(pixels: Int, budget: Int) -> Int? {
        guard count == 3, flat >= 0.70, change <= 0.18, ink / 3 >= 0.0015 else { return nil }
        // Charge for fine strokes, changed area and texture independently.
        // Dense or animated screens get more bits than sparse whiteboards.
        let cost = 0.021 + 1.3 * ink / 3 + 0.4 * change + 0.48 * max(0, 0.86 - flat)
        return min(budget, max(90_000, Int(cost * Double(pixels))))
    }

    static func probe(_ asset: AVAsset) -> ScreenProfile? {
        let generator = AVAssetImageGenerator(asset: asset)
        generator.maximumSize = CGSize(width: 768, height: 768)
        let tolerance = CMTime(seconds: min(2, asset.duration.seconds * 0.05), preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        var profile = ScreenProfile()
        for fraction in [0.07, 0.50, 0.91] {
            let time = CMTimeMultiplyByFloat64(asset.duration, multiplier: fraction)
            guard let image = try? generator.copyCGImage(at: time, actualTime: nil) else { return nil }
            let w = image.width, h = image.height
            guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                    bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(),
                    bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return nil }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            guard let data = ctx.data else { return nil }
            let luma = UnsafeBufferPointer(start: data.assumingMemoryBound(to: UInt8.self), count: w*h)
            guard profile.observe(Array(luma), width: w) else { return nil }
        }
        return profile
    }
}

// Compare against the last *encoded* frame, so many small changes accumulate.
// Stagger the grid to reduce blind spots along horizontal/vertical pen strokes.
struct FrameGate {
    private var reference: [UInt8] = []
    private var scratch: [UInt8] = []
    private(set) var widespreadMotion = false

    mutating func select(_ image: CVPixelBuffer, elapsed: Double) -> Bool {
        widespreadMotion = false
        guard CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess else { return true }
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard CVPixelBufferGetPlaneCount(image) == 2,
              let yPlane = CVPixelBufferGetBaseAddressOfPlane(image, 0),
              let uvPlane = CVPixelBufferGetBaseAddressOfPlane(image, 1) else { return true }
        let w = CVPixelBufferGetWidth(image), h = CVPixelBufferGetHeight(image)
        let pitch = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let uvPitch = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
        let luma = yPlane.assumingMemoryBound(to: UInt8.self)
        let uv = uvPlane.assumingMemoryBound(to: UInt8.self)
        let step = max(3, (max(w, h) / 360) | 1)
        scratch.removeAll(keepingCapacity: true)
        for y in stride(from: 0, to: h - step, by: step) {
            let row = luma + y * pitch
            var offset = y / step * 5 % step
            for x in stride(from: y / step * 2 % step, to: w, by: step) {
                scratch.append(row[offset * pitch + x])
                offset += 2
                if offset >= step { offset -= step }
            }
        }
        // Color-only changes (e.g. a highlight) may have the same luminance.
        for y in stride(from: 0, to: h/2, by: step) {
            let row = uv + y * uvPitch
            for x in stride(from: 0, to: w - 1, by: 2 * step) {
                scratch.append(row[x])
                scratch.append(row[x+1])
            }
        }
        if reference.count == scratch.count && elapsed < 0.5 {
            var strong = 0, weak = 0
            for i in scratch.indices {
                let delta = abs(Int(scratch[i]) - Int(reference[i]))
                if delta > 30 { strong += 1 }
                if delta > 8 { weak += 1 }
                if strong >= 2 || weak >= 15 { break }
            }
            if strong < 2 && weak < 15 { return false }
            // Three probes can miss an embedded movie. Estimate how much of
            // the image is moving without rescanning every sample.
            var moving = 0
            for i in stride(from: 0, to: scratch.count, by: 37) {
                if abs(Int(scratch[i]) - Int(reference[i])) > 25 { moving += 1 }
            }
            widespreadMotion = moving * 37 * 5 > scratch.count
        }
        swap(&reference, &scratch)
        return true
    }
}

struct ScreenEncoder {
    let source: AVAsset
    let track: AVAssetTrack
    let settings: [String: Any]

    init?(_ asset: AVAsset, bytes: Int64) {
        let videos = asset.tracks(withMediaType: .video)
        let audio = asset.tracks(withMediaType: .audio)
        guard let video = videos.first, videos.count == 1, audio.count <= 1,
              asset.tracks.count == 1 + audio.count, asset.duration.seconds.isFinite,
              video.timeRange.duration.seconds >= 4, video.timeRange.duration.seconds.isFinite,
              video.timeRange.start == .zero, video.preferredTransform == .identity,
              !video.hasMediaCharacteristic(.containsHDRVideo),
              !video.hasMediaCharacteristic(.containsAlphaChannel),
              min(video.naturalSize.width, video.naturalSize.height) >= 480,
              let profile = ScreenProfile.probe(asset) else { return nil }
        let size = video.naturalSize
        let scale = min(1, 1728 / max(size.width, size.height))
        let width = Int((size.width * scale / 2).rounded()) * 2
        let height = Int((size.height * scale / 2).rounded()) * 2
        let budget = Int(min(3_500_000, Double(bytes) * 8 / video.timeRange.duration.seconds))
        guard let bps = profile.bitrate(pixels: width * height, budget: budget) else { return nil }
        source = asset
        track = video
        settings = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoEncoderSpecificationKey: [
                kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder as String: true
            ],
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bps,
                AVVideoMaxKeyFrameIntervalDurationKey: 30.0,
                AVVideoExpectedSourceFrameRateKey: 30,
                AVVideoAllowFrameReorderingKey: false
            ]
        ]
    }

    func write(to url: URL) throws -> Bool {
        let reader = try AVAssetReader(asset: source)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let frames = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        ])
        frames.alwaysCopiesSampleData = false
        guard writer.canApply(outputSettings: settings, forMediaType: .video) else { return false }
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        guard reader.canAdd(frames), writer.canAdd(video) else { return false }
        reader.add(frames)
        writer.add(video)

        var audio: (AVAssetReaderTrackOutput, AVAssetWriterInput)?
        if let sound = source.tracks(withMediaType: .audio).first {
            guard let format = sound.formatDescriptions.first, sound.timeRange.start == .zero else { return false }
            let hint = format as! CMFormatDescription
            guard CMFormatDescriptionGetMediaSubType(hint) == kAudioFormatMPEG4AAC else { return false }
            let src = AVAssetReaderTrackOutput(track: sound, outputSettings: nil)
            let dst = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: hint)
            guard reader.canAdd(src), writer.canAdd(dst) else { return false }
            reader.add(src)
            writer.add(dst)
            audio = (src, dst)
        }

        guard reader.startReading(), writer.startWriting() else { return false }
        defer {
            if reader.status == .reading { reader.cancelReading() }
            if writer.status == .writing { writer.cancelWriting() }
        }
        writer.startSession(atSourceTime: .zero)
        let group = DispatchGroup()
        if let (src, dst) = audio {
            group.enter()
            dst.requestMediaDataWhenReady(on: DispatchQueue(label: "kroshka.audio")) {
                while dst.isReadyForMoreMediaData {
                    guard let packet = src.copyNextSampleBuffer() else {
                        dst.markAsFinished()
                        group.leave()
                        return
                    }
                    if !dst.append(packet) {
                        writer.cancelWriting()
                        group.leave()
                        return
                    }
                }
            }
        }

        var gate = FrameGate()
        var last = -1.0, checked = -1.0
        var motionStart: Double?
        var percent = 0
        var current = frames.copyNextSampleBuffer()
        while let sample = current {
            // Timing metadata can omit sample durations. Look ahead once to
            // always emit the actual last frame, including on an idle screen.
            current = frames.copyNextSampleBuffer()
            let pts = sample.presentationTimeStamp.seconds
            guard pts.isFinite, pts >= 0, pts <= source.duration.seconds else { return false }
            if current != nil {
                guard pts - checked >= 0.030 else { continue }
                checked = pts
                guard let image = CMSampleBufferGetImageBuffer(sample) else { return false }
                let selected = gate.select(image, elapsed: pts - last)
                if gate.widespreadMotion {
                    if let start = motionStart, pts - start >= 0.5 { return false }
                    motionStart = motionStart ?? pts
                } else {
                    motionStart = nil
                }
                if !selected { continue }
            }
            while !video.isReadyForMoreMediaData && writer.status == .writing { usleep(300) }
            guard writer.status == .writing, video.append(sample) else { return false }
            last = pts
            let progress = Int(pts * 99 / source.duration.seconds)
            if progress > percent {
                percent = progress
                print("percent=\(progress)")
                fflush(stdout)
            }
        }
        video.markAsFinished()
        while group.wait(timeout: .now() + 0.1) == .timedOut {
            if writer.status != .writing || reader.status == .failed { return false }
        }
        guard reader.status == .completed, writer.status == .writing else { return false }
        writer.endSession(atSourceTime: source.duration)
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        return writer.status == .completed
    }
}
