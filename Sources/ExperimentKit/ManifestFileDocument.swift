import Foundation

/// A manifest as it is written to a file: every modeled field, plus each
/// top-level key this build does not model, with its value exactly as read
/// (`ExactJSONValue`: a 64-bit integer stays that integer).
///
/// The Mac decodes a typed `ExperimentManifest`. Before this, a key the typed
/// structure did not know was dropped, so an older app that loaded and re-saved
/// a draft written by a newer engine or client silently lost the newer fields
/// (a declared primary outcome, a freeze stamp, anything added later). The
/// decoder now keeps those keys in `unknownTopLevelFields`, and every writer
/// of a manifest file encodes through this type so they survive.
///
/// The typed encoding (`JSONEncoder().encode(manifest)`) is unchanged and still
/// excludes them, which is what keeps `ExperimentStore.manifestHash` and every
/// existing Swift-stamped hash byte-identical. Freeze refuses a draft that
/// carries such keys (`ManifestMutationPolicy.admitFreeze`), so no manifest
/// this build freezes holds content its freeze hash does not cover.
///
/// A sweep's selection block inside a condition is carried the same way, by
/// `CarriedSelection`, with one difference: this build freezes such a study,
/// so `ExperimentStore.freezeContentHash` covers the carried keys.
public struct ManifestFileDocument: Encodable {
    public let manifest: ExperimentManifest

    public init(_ manifest: ExperimentManifest) {
        self.manifest = manifest
    }

    public func encode(to encoder: Encoder) throws {
        try manifest.encode(to: encoder)
        guard !manifest.unknownTopLevelFields.isEmpty else { return }
        // A second keyed container at the same level writes into the same
        // JSON object the typed encoding just filled.
        var container = encoder.container(keyedBy: Key.self)
        for (name, value) in manifest.unknownTopLevelFields {
            try container.encode(value, forKey: Key(name))
        }
    }

    /// The pretty-printed, key-sorted bytes every manifest file is written as.
    public static func data(_ manifest: ExperimentManifest) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard manifest.conditions.contains(where: { $0.selection?.carried.spellings.isEmpty == false })
        else { return try encoder.encode(ManifestFileDocument(manifest)) }
        let mark = newMark()
        encoder.userInfo[spellingMark] = mark
        let text = String(decoding: try encoder.encode(ManifestFileDocument(manifest)), as: UTF8.self)
        return Data(
            text.replacingOccurrences(
                of: "\"\(mark)([^\"]*)\"", with: "$1", options: .regularExpression
            ).utf8)
    }

    /// The top-level keys of the document being decoded that
    /// `ExperimentManifest.CodingKeys` does not name, with their values.
    static func unknownFields(in decoder: Decoder) throws -> [String: ExactJSONValue] {
        let container = try decoder.container(keyedBy: Key.self)
        var unknown: [String: ExactJSONValue] = [:]
        for key in container.allKeys where ExperimentManifest.CodingKeys(stringValue: key.stringValue) == nil {
            unknown[key.stringValue] = try container.decode(ExactJSONValue.self, forKey: key)
        }
        return unknown
    }

    /// The refusal for freezing a manifest that carries unknown keys, or nil.
    static func freezeRefusal(_ manifest: ExperimentManifest) -> ExperimentError? {
        let names = manifest.unknownTopLevelFields.keys.sorted()
        guard !names.isEmpty else { return nil }
        let listed = names.map { "'\($0)'" }.joined(separator: ", ")
        return .refusing(
            .missingPrerequisite,
            "cannot freeze '\(manifest.name)': it has settings this version of SteerLab "
                + "does not recognise (\(listed)). They were written by a newer version of "
                + "SteerLab or by the Python client, and are kept in the draft, but a freeze "
                + "here would stamp a freeze hash that does not cover them.",
            repair: "Update SteerLab to the current release and freeze again, or freeze with "
                + "the client that wrote them: steerlab experiment freeze \(manifest.name)")
    }

    struct Key: CodingKey {
        let stringValue: String
        var intValue: Int? { nil }
        init(_ string: String) { stringValue = string }
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }
}

/// What a sweep's selection block holds that `SelectionProvenance` does not
/// model, kept so a Mac save, an adoption, and a comparison see the whole
/// block the engine wrote (its answer counts, the marker that holds a winner
/// back, the judgment run that chose it).
///
/// It belongs to the one block it was read with: a block built in code has
/// none, and `SelectionProvenance` clears it when its run or its cell is
/// changed in place, so a replacement never inherits an earlier choice's
/// evidence.
public struct CarriedSelection: Sendable, Equatable {
    /// The keys the typed encoding does not write, nested as the block nests
    /// them, with their exact values. An array holds, at each position, what
    /// is carried for that element (null for nothing).
    public internal(set) var fields: [String: ExactJSONValue] = [:]
    /// How the file spells what no `JSONEncoder` writes that way, by path: a
    /// whole number written `1.0` or `1e+16`, and an explicit null for a key
    /// the typed encoding omits. Used only where a manifest file is written,
    /// and only while the value at the path is still the same; it is spelling,
    /// not content, so equality and every hash ignore it.
    var spellings: [[String]: String] = [:]

    public init() {}

    public static func == (lhs: Self, rhs: Self) -> Bool { lhs.fields == rhs.fields }

    /// What `raw` holds beyond `typed`, its own typed encoding. `modelled`
    /// names the block's typed keys: a null there means absent.
    init(raw: [String: ExactJSONValue], typed: [String: ExactJSONValue], modelled: (String) -> Bool) {
        var nulls: [[String]: String] = [:]
        func beyond(_ raw: ExactJSONValue, _ typed: ExactJSONValue, _ path: [String]) -> ExactJSONValue? {
            switch (raw, typed) {
            case (.object(let raw), .object(let typed)):
                var found: [String: ExactJSONValue] = [:]
                for (key, value) in raw {
                    let place = path + [key]
                    if let known = typed[key] {
                        found[key] = beyond(value, known, place)
                    } else if value == .null, path.count > 0 || modelled(key) {
                        nulls[place] = "null"
                    } else {
                        found[key] = value
                    }
                }
                return found.isEmpty ? nil : .object(found)
            case (.array(let raw), .array(let typed)) where raw.count == typed.count:
                let found = zip(raw, typed).enumerated().map { index, pair in
                    beyond(pair.0, pair.1, path + [String(index)])
                }
                return found.contains { $0 != nil } ? .array(found.map { $0 ?? .null }) : nil
            default:
                return nil
            }
        }
        if case .object(let found)? = beyond(.object(raw), .object(typed), []) { fields = found }
        spellings = nulls
    }

    /// `typed` with the carried keys put back.
    func merged(into typed: ExactJSONValue) -> ExactJSONValue {
        func merge(_ typed: ExactJSONValue, _ carried: ExactJSONValue) -> ExactJSONValue {
            switch (typed, carried) {
            case (.object(var typed), .object(let carried)):
                for (key, value) in carried {
                    typed[key] = typed[key].map { merge($0, value) } ?? value
                }
                return .object(typed)
            case (.array(let typed), .array(let carried)) where typed.count == carried.count:
                return .array(zip(typed, carried).map { merge($0, $1) })
            default:
                return typed
            }
        }
        return merge(typed, .object(fields))
    }

    /// `block` with each recorded spelling in place, as the string `mark` +
    /// spelling, which `ManifestFileDocument.data` writes bare.
    func spelled(_ block: ExactJSONValue, mark: String) -> ExactJSONValue {
        func put(_ text: String, _ value: ExactJSONValue?, _ path: ArraySlice<String>) -> ExactJSONValue? {
            guard let step = path.first else {
                let same = text == "null" ? value == nil : value == Self.number(text)
                return same ? .string(mark + text) : value
            }
            switch value {
            case .object(var object)?:
                object[step] = put(text, object[step], path.dropFirst())
                return .object(object)
            case .array(var array)?:
                guard let index = Int(step), array.indices.contains(index),
                    let element = put(text, array[index], path.dropFirst())
                else { return value }
                array[index] = element
                return .array(array)
            default:
                return value
            }
        }
        return spellings.reduce(block) { put($1.value, $0, $1.key[...]) ?? $0 }
    }

    /// Record the numbers of `block` (a tree from `ManifestFileDocument.marked`)
    /// that an encoder would write another way.
    mutating func readSpellings(_ block: ExactJSONValue, mark: String) {
        func read(_ value: ExactJSONValue, _ path: [String]) {
            switch value {
            case .object(let object):
                for (key, value) in object { read(value, path + [key]) }
            case .array(let array):
                for (index, value) in array.enumerated() { read(value, path + [String(index)]) }
            case .string(let text) where text.hasPrefix(mark):
                let literal = String(text.dropFirst(mark.count))
                guard let number = Self.number(literal), let written = try? JSONEncoder().encode(number),
                    String(decoding: written, as: UTF8.self) != literal
                else { return }
                spellings[path] = literal
            default:
                break
            }
        }
        read(block, [])
    }

    private static func number(_ literal: String) -> ExactJSONValue? {
        try? JSONDecoder().decode(ExactJSONValue.self, from: Data(literal.utf8))
    }
}

extension ManifestFileDocument {
    /// Set by `data` alone: how a selection block marks a spelling.
    static let spellingMark = CodingUserInfoKey(rawValue: "steerlab.manifest-spelling-mark")!

    static func newMark() -> String { "steerlab-\(UUID().uuidString)-" }

    /// A manifest read from its file's bytes, with the file's spelling of each
    /// selection block's numbers (`CarriedSelection.spellings`), which a
    /// decoder does not report. Every reader whose result is saved again uses
    /// this one.
    static func manifest(from data: Data) throws -> ExperimentManifest {
        var manifest = try JSONDecoder().decode(ExperimentManifest.self, from: data)
        guard manifest.conditions.contains(where: { $0.selection != nil }) else { return manifest }
        let mark = newMark()
        guard case .object(let document)? = marked(data, mark: mark),
            case .array(let conditions)? = document["conditions"],
            conditions.count == manifest.conditions.count
        else { return manifest }
        for (index, condition) in conditions.enumerated() {
            guard case .object(let fields) = condition, let block = fields["selection"] else { continue }
            manifest.conditions[index].selection?.carried.readSpellings(block, mark: mark)
        }
        return manifest
    }

    /// `data`'s document with every number as the string `mark` + its text;
    /// nil when it is not UTF-8 JSON.
    static func marked(_ data: Data, mark: String) -> ExactJSONValue? {
        var out = Data()
        var inString = false
        var escaped = false
        var inNumber = false
        for byte in data {
            if inString {
                out.append(byte)
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            let digit = (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte)
            if inNumber {
                if digit || "+-.eE".utf8.contains(byte) {
                    out.append(byte)
                    continue
                }
                out.append(UInt8(ascii: "\""))
                inNumber = false
            } else if digit || byte == UInt8(ascii: "-") {
                out.append(contentsOf: "\"\(mark)".utf8)
                inNumber = true
            }
            out.append(byte)
            if byte == UInt8(ascii: "\"") { inString = true }
        }
        return try? JSONDecoder().decode(ExactJSONValue.self, from: out)
    }
}
