// Standalone macOS helper. Rust supervises cancellation and validates before publishing.
import AVFoundation
import Foundation

@main
struct Export {
    static func main() {
        let args = CommandLine.arguments
        guard args.count == 5 || args.count == 6, let bytes = Int64(args[3]), bytes > 0 else { exit(2) }
        let source = AVURLAsset(url: URL(fileURLWithPath: args[1]))
        let output = URL(fileURLWithPath: args[2])
        guard !FileManager.default.fileExists(atPath: output.path) else { exit(2) }
        if args.last == "compact", let screen = ScreenEncoder(source, bytes: bytes) {
            if (try? screen.write(to: output)) == true {
                print("screen=hevc")
                return
            }
            // The Rust caller supplies a fresh path in its private working directory.
            // Release failed hardware exports before starting the standard preset.
            try? FileManager.default.removeItem(at: output)
        }
        let preset: String
        switch args[4] {
        case "1080": preset = AVAssetExportPreset1920x1080
        case "720": preset = AVAssetExportPreset1280x720
        case "540": preset = AVAssetExportPreset960x540
        default: preset = AVAssetExportPreset640x480
        }
        guard let session = AVAssetExportSession(asset: source, presetName: preset) else {
            fputs("Unsupported video preset", stderr)
            exit(1)
        }
        session.fileLengthLimit = bytes
        session.outputURL = output
        session.outputFileType = .mp4
        session.shouldOptimizeForNetworkUse = false

        let done = DispatchSemaphore(value: 0)
        session.exportAsynchronously { done.signal() }
        while done.wait(timeout: .now() + 0.25) == .timedOut {
            print("percent=\(Int(session.progress * 100))")
            fflush(stdout)
        }
        guard session.status == .completed else {
            fputs(session.error?.localizedDescription ?? "Video export failed", stderr)
            exit(1)
        }
    }
}
