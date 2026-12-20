import Foundation

/// A JSON document whose strings carry an unpaired UTF-16 surrogate escape
/// (`\ud800` with no low half after it, or a low half on its own), made
/// decodable.
///
/// JSON can carry such an escape, and a server's record can (Python writes
/// one when a string holds a lone surrogate). Foundation's `JSONDecoder` and
/// `JSONSerialization` refuse the WHOLE document for it, so one bad file
/// name in a note would fail the job listing and with it every import. This
/// rewrites each unpaired escape as `�`, the replacement character,
/// and leaves every other byte as it was; the evidence advisory shows U+FFFD
/// as `?` (`EvidenceAdvisory.isUnsafe`), as the Python client shows the lone
/// surrogate itself. One pass over the bytes, and no copy when there is
/// nothing to repair.
enum JSONSurrogates {
    static func repairing(_ data: Data) -> Data {
        let bytes = [UInt8](data)
        let backslash = UInt8(ascii: "\\")
        let u = UInt8(ascii: "u")
        func hex(_ at: Int) -> UInt32? {
            guard at + 4 <= bytes.count else { return nil }
            var value: UInt32 = 0
            for byte in bytes[at..<(at + 4)] {
                let digit: UInt32
                switch byte {
                case UInt8(ascii: "0")...UInt8(ascii: "9"): digit = UInt32(byte - 48)
                case UInt8(ascii: "a")...UInt8(ascii: "f"): digit = UInt32(byte - 87)
                case UInt8(ascii: "A")...UInt8(ascii: "F"): digit = UInt32(byte - 55)
                default: return nil
                }
                value = value * 16 + digit
            }
            return value
        }
        // The `\uXXXX` escape starting at `at`, when there is one.
        func escape(_ at: Int) -> UInt32? {
            guard at + 1 < bytes.count, bytes[at] == backslash, bytes[at + 1] == u else {
                return nil
            }
            return hex(at + 2)
        }
        var out: [UInt8]? = nil
        var copied = 0
        var index = 0
        let replacement = Array("\\ufffd".utf8)
        func replace(_ start: Int) {
            if out == nil { out = []; out!.reserveCapacity(bytes.count) }
            out!.append(contentsOf: bytes[copied..<start])
            out!.append(contentsOf: replacement)
            copied = start + 6
        }
        while index < bytes.count {
            guard bytes[index] == backslash else { index += 1; continue }
            guard let unit = escape(index) else {
                // Any other escape (`\\`, `\"`, …) is two bytes: skip both,
                // so an escaped backslash never starts a `\u` here.
                index += 2
                continue
            }
            if (0xD800...0xDBFF).contains(unit) {
                if let low = escape(index + 6), (0xDC00...0xDFFF).contains(low) {
                    index += 12
                    continue
                }
                replace(index)
            } else if (0xDC00...0xDFFF).contains(unit) {
                replace(index)
            }
            index += 6
        }
        guard var out else { return data }
        out.append(contentsOf: bytes[copied...])
        return Data(out)
    }
}
