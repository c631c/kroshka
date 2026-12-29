// Run on macOS with the command in README.md. No camera or codec is needed.
import CoreVideo
import Foundation

@main
struct ScreenTests {
    static func main() {
        let width = 160
        let blank = [UInt8](repeating: 225, count: width * 90)
        var strokes = blank
        for y in 15..<60 {
            for x in stride(from: 12, to: 140, by: 18) {
                strokes[y * width + x] = 24
            }
        }
        var empty = ScreenProfile()
        var screen = ScreenProfile()
        for _ in 0..<3 {
            precondition(empty.observe(blank, width: width))
            precondition(screen.observe(strokes, width: width))
        }
        precondition(empty.bitrate(pixels: 2_000_000, budget: 400_000) == nil)
        let rate = screen.bitrate(pixels: 2_000_000, budget: 400_000)!
        precondition((90_000..<400_000).contains(rate))
        precondition(screen.bitrate(pixels: 2_000_000, budget: 100_000) == 100_000)
        var texture = ScreenProfile()
        let stripes = blank.indices.map { UInt8(truncatingIfNeeded: $0 * 73) }
        precondition(!texture.observe(stripes, width: width))
        var motion = ScreenProfile()
        precondition(motion.observe(strokes, width: width))
        precondition(!motion.observe([UInt8](repeating: 0, count: blank.count), width: width))

        var buffer: CVPixelBuffer?
        precondition(CVPixelBufferCreate(nil, width, 90,
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, nil, &buffer) == kCVReturnSuccess)
        let image = buffer!
        func paint(_ luma: UInt8, _ chroma: UInt8) {
            precondition(CVPixelBufferLockBaseAddress(image, []) == kCVReturnSuccess)
            for plane in 0..<2 {
                let pitch = CVPixelBufferGetBytesPerRowOfPlane(image, plane)
                let rows = CVPixelBufferGetHeightOfPlane(image, plane)
                memset(CVPixelBufferGetBaseAddressOfPlane(image, plane)!,
                       Int32(plane == 0 ? luma : chroma), pitch * rows)
            }
            CVPixelBufferUnlockBaseAddress(image, [])
        }
        var gate = FrameGate()
        paint(100, 128)
        precondition(gate.select(image, elapsed: 0))
        precondition(!gate.select(image, elapsed: 0.05))
        precondition(gate.select(image, elapsed: 0.5))
        paint(105, 128)
        precondition(!gate.select(image, elapsed: 0.05))
        paint(110, 128)
        precondition(gate.select(image, elapsed: 0.1))  // cumulative change
        paint(110, 148)
        precondition(gate.select(image, elapsed: 0.05)) // color-only change
        precondition(CVPixelBufferLockBaseAddress(image, []) == kCVReturnSuccess)
        let pitch = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let luma = CVPixelBufferGetBaseAddressOfPlane(image, 0)!
        for y in 13..<25 { memset(luma + pitch*y + 37, 16, 3) }
        CVPixelBufferUnlockBaseAddress(image, [])
        precondition(gate.select(image, elapsed: 0.05)) // small stroke
        precondition(!gate.widespreadMotion)
        paint(220, 128)
        precondition(gate.select(image, elapsed: 0.05))
        precondition(gate.widespreadMotion)
        print("Screen and frame selection checks passed")
    }
}
