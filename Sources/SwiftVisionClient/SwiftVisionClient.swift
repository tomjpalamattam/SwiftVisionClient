// The Swift Programming Language
// https://docs.swift.org/swift-book

// swift build && swift run SwiftVisionClient test.png

import Foundation
import FoundationNetworking 

struct PredictionResponse: Codable {
    let result: Int
    let status: String
}

@main
struct RunUploader {
    static func main() async {
        let imagePath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "test.png"
        print("Uploading: \(imagePath)")

        do {
            let response = try await uploadImageAsync(imagePath: imagePath)
            print("Result:", response.result)
            print("Status:", response.status)

        } catch {
            print("Error:", error.localizedDescription)
        }
    }
}

func uploadImageAsync(imagePath: String) async throws -> PredictionResponse {
    // 1. Read image data
    guard let imageData = try? Data(contentsOf: URL(fileURLWithPath: imagePath)) else {
        throw NSError(domain: "ImageUploader", code: 1, userInfo: [NSLocalizedDescriptionKey: "Could not load image at path \(imagePath)"])
    }

    // 2. Create request
    guard let url = URL(string: "http://127.0.0.1:8000/inference") else {
        throw NSError(domain: "ImageUploader", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid API URL"])
    }

    var request = URLRequest(url: url)
    request.httpMethod = "POST"

    let boundary = "Boundary-\(UUID().uuidString)"
    request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

    // 3. Build multipart body
    var body = Data()
    body.append("--\(boundary)\r\n".data(using: .utf8)!)
    body.append("Content-Disposition: form-data; name=\"file\"; filename=\"image.jpg\"\r\n".data(using: .utf8)!)
    body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
    body.append(imageData)
    body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
    request.httpBody = body

    // 4. Send & decode
    let (data, response) = try await URLSession.shared.data(for: request)

    if let httpResponse = response as? HTTPURLResponse, httpResponse.statusCode != 200 {
        let raw = String(data: data, encoding: .utf8) ?? "No data"
        throw NSError(domain: "ImageUploader", code: httpResponse.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(httpResponse.statusCode): \(raw)"])
    }

    return try JSONDecoder().decode(PredictionResponse.self, from: data)
}