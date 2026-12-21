import CryptoKit
import Foundation
import SteeringKit

/// What a J-lens token direction says it is, read from its sidecar.
///
/// A derived direction (server `jlens/derive.py`) records its lens provenance
/// as flat keys beside the ordinary sidecar fields; `block` gathers them into
/// the nested `jlensSource` block that travels into a study's manifest pin.
/// The derivation identity hash is recomputable from those keys, the model,
/// and the revision, and the sidecar's `stimulusSetHash` is
/// `jlens:<identity>`, so the three must agree.
///
/// Server twin: `jlens/provenance.py` (same keys, same refusal sentences, and
/// the same identity hash as `derive.derivation_identity_hash`).
public enum JLensProvenance {

    /// The sidecar and manifest-pin key of the nested block.
    public static let blockKey = "jlensSource"

    /// The prefix on a derived direction's `stimulusSetHash`.
    public static let stimulusPrefix = "jlens:"

    /// The block's keys, each read from the flat sidecar key beside it.
    static let fields: [(key: String, flat: String)] = [
        ("derivationIdentityHash", "derivationIdentityHash"),
        ("lensID", "sourceLensID"),
        ("lensSourceSHA256", "sourceLensSHA256"),
        ("tokenID", "tokenID"),
        ("tokenPiece", "tokenPiece"),
        ("modelRevision", "revision"),
        ("directionConvention", "directionConvention"),
        ("readoutConvention", "readoutConvention"),
    ]

    /// Keys without which the identity cannot be recomputed.
    static let required = [
        "derivationIdentityHash", "lensID", "tokenID", "directionConvention",
        "readoutConvention",
    ]

    /// The repair for a record whose provenance is missing or does not match.
    public static let repair =
        "Derive the direction again (steerlab-server jlens derive <lens-id> "
        + "<model-id> --token-id N --corpus <path>) and attach the new "
        + "artifact."

    /// The `jlensSource` block for a lens direction's raw sidecar, or nil
    /// when the sidecar records none of its provenance.
    public static func block(_ sidecar: [String: Any]) -> [String: SidecarJSON]? {
        if let nested = sidecar[blockKey] as? [String: Any] {
            return nested.mapValues(json)
        }
        var out: [String: SidecarJSON] = [:]
        for field in fields {
            out[field.key] = json(sidecar[field.flat] ?? NSNull())
        }
        if required.allSatisfy({ out[$0] == .null }) { return nil }
        return out
    }

    /// The derivation identity those provenance values hash to, or nil when
    /// the token id is not a whole number.
    public static func identity(
        _ provenance: [String: SidecarJSON], modelID: String
    ) -> String? {
        guard case .number(let token)? = provenance["tokenID"],
            token == token.rounded(), abs(token) < 1e15
        else { return nil }
        func text(_ key: String) -> String {
            switch provenance[key] {
            case .string(let value)?: return quoted(value)
            case .null?, nil: return "null"
            case .some(let other): return quoted(describe(other))
            }
        }
        // Python's json.dumps(sort_keys=True, separators=(",", ":")), the
        // keys in sorted order.
        let canonical =
            "{\"directionConvention\":" + text("directionConvention")
            + ",\"lensID\":" + text("lensID")
            + ",\"lensSourceSHA256\":" + text("lensSourceSHA256")
            + ",\"modelID\":" + quoted(modelID)
            + ",\"readoutConvention\":" + text("readoutConvention")
            + ",\"recipeMethod\":" + quoted(ExtractionMethod.jlensTokenDirection.rawValue)
            + ",\"revision\":" + text("modelRevision")
            + ",\"tokenID\":" + String(Int64(token)) + "}"
        return SHA256.hash(data: Data(canonical.utf8))
            .map { String(format: "%02x", $0) }.joined()
    }

    /// Why a lens direction's record cannot be attached, or nil.
    public static func problem(
        _ sidecar: [String: Any], artifact: String
    ) -> String? {
        let provenance = block(sidecar)
        let missing = required.filter { key in
            switch provenance?[key] {
            case nil, .null?: return true
            case .string(let value)?: return value.isEmpty
            default: return false
            }
        }
        if !missing.isEmpty {
            return "vector artifact '\(artifact)' is a J-lens token direction "
                + "but carries no J-lens provenance ("
                + missing.joined(separator: ", ")
                + " missing), so nothing says which lens and token it came "
                + "from. " + repair
        }
        let modelID = sidecar["modelID"] as? String ?? "None"
        let expected = provenance.flatMap { identity($0, modelID: modelID) }
        var recorded: String?
        if case .string(let value)? = provenance?["derivationIdentityHash"] {
            recorded = value
        }
        let stimulus = sidecar["stimulusSetHash"] as? String ?? ""
        if expected == nil || expected != recorded
            || stimulus != stimulusPrefix + (recorded ?? "")
        {
            return "vector artifact '\(artifact)' is a J-lens token direction "
                + "whose provenance does not match its identity: its lens, "
                + "token, model, revision, and conventions do not hash to the "
                + "derivationIdentityHash and jlens: stimulus hash it records. "
                + repair
        }
        return nil
    }

    // MARK: - JSON helpers

    static func json(_ value: Any) -> SidecarJSON {
        switch value {
        case is NSNull: return .null
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return .bool(number.boolValue)
            }
            return .number(number.doubleValue)
        case let string as String: return .string(string)
        case let array as [Any]: return .array(array.map(json))
        case let object as [String: Any]: return .object(object.mapValues(json))
        default: return .null
        }
    }

    private static func describe(_ value: SidecarJSON) -> String {
        switch value {
        case .string(let value): return value
        case .number(let value): return String(value)
        case .bool(let value): return value ? "true" : "false"
        default: return ""
        }
    }

    /// A JSON string literal as Python's `json.dumps` writes it by default
    /// (`ensure_ascii=True`): non-ASCII as lowercase `\uXXXX` UTF-16 units.
    static func quoted(_ value: String) -> String {
        var out = "\""
        for unit in value.utf16 {
            switch unit {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x20...0x7E: out.unicodeScalars.append(Unicode.Scalar(unit)!)
            default: out += String(format: "\\u%04x", unit)
            }
        }
        return out + "\""
    }
}
