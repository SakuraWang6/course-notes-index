import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    fputs("Usage: apple_vision_ocr <image_path>\n", stderr)
    exit(1)
}

let imagePath = CommandLine.arguments[1]
let url = URL(fileURLWithPath: imagePath)

guard let nsImage = NSImage(contentsOf: url),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(imagePath)\n", stderr)
    exit(2)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["zh-Hans", "en-US"]
request.usesLanguageCorrection = true

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
    let observations = request.results ?? []
    var lines: [String] = []
    for obs in observations {
        if let top = obs.topCandidates(1).first {
            let txt = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if !txt.isEmpty {
                lines.append(txt)
            }
        }
    }
    print(lines.joined(separator: "\n"))
} catch {
    fputs("Vision OCR error: \(error)\n", stderr)
    exit(3)
}
