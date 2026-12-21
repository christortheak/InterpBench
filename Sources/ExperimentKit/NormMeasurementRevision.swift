import Foundation
import SteeringKit

/// Which checkpoint a vector's residual norms were measured on, and the
/// advisory when it is not the one a study or an agent pins.
///
/// A vector record's extraction revision (its `revision`) and the revision its
/// residual norms were MEASURED on are separate facts. A legacy record can
/// carry no extraction revision yet a known measurement revision: the stored
/// table it was stamped from (`normTable.identity.revision`), or the
/// measurement made for it (`normBackfill.measurementRevision`). When that
/// revision is a full commit other than the pinned one, it is said, never
/// refused: nothing in a run changes, and no extraction revision is written.
///
/// Server twin: `experiment/norm_revision.py` (the same reading and the same
/// sentence, pinned by `Tests/Fixtures/cross-engine/jlens-attach.json`).
public enum NormMeasurementRevision {

    private static func text(_ value: SidecarJSON?) -> String? {
        guard case .string(let raw)? = value else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// The revision a record's residual norms were measured on, when it
    /// says: its `normTable` stamp's identity, else its
    /// `normBackfill.measurementRevision`.
    public static func measurementRevision(
        normTable: SidecarJSON?, normBackfill: SidecarJSON?
    ) -> String? {
        if case .object(let table)? = normTable, case .object(let identity)? = table["identity"],
            let revision = text(identity["revision"])
        {
            return revision
        }
        if case .object(let backfill)? = normBackfill {
            return text(backfill["measurementRevision"])
        }
        return nil
    }

    /// The same, read from a raw sidecar.
    public static func measurementRevision(_ record: [String: Any]) -> String? {
        measurementRevision(
            normTable: record["normTable"].map(JLensProvenance.json),
            normBackfill: record["normBackfill"].map(JLensProvenance.json))
    }

    private static func isFullCommit(_ value: String) -> Bool {
        value.utf8.count == 40
            && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    /// Whether two revisions are both full commits (compared without regard
    /// to case) and name different commits. Anything else says nothing.
    public static func differs(_ measured: String?, _ pinned: String?) -> Bool {
        let a = (measured ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let b = (pinned ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return isFullCommit(a) && isFullCommit(b) && a != b
    }

    /// The shared sentence. `subject` names the vector as the caller does;
    /// `whose` is "the study's pinned" or "the agent's".
    public static func advisory(
        subject: String, model: String, measured: String, pinned: String, whose: String
    ) -> String {
        "\(subject) has residual norms measured on revision \(measured) of \(model), not on "
            + "\(whose) revision \(pinned): its residual-norm denominator, and so every "
            + "strength in norm units, was measured on the other checkpoint. To measure it on "
            + "revision \(pinned), run steerlab-server vectors backfill-norms on the vector it "
            + "was made from (the sourceArtifact in its normBackfill block) with --revision "
            + "\(pinned) --remeasure, or the vector-norms job with revision \(pinned) and "
            + "remeasure set, then use the new artifact. Nothing is refused, and a run is not "
            + "changed"
    }

    /// The advisory for one record's measurement revision, or nil when it is
    /// unknown or is not a different full commit.
    public static func note(
        subject: String, measured: String?, model: String, pinned: String?, whose: String
    ) -> String? {
        guard let measured, let pinned, differs(measured, pinned) else { return nil }
        return advisory(
            subject: subject, model: model, measured: measured,
            pinned: pinned.trimmingCharacters(in: .whitespacesAndNewlines), whose: whose)
    }
}
