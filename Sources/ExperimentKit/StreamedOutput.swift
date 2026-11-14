import Foundation

/// What a streaming verb printed, kept so that its envelope can carry it too.
///
/// A verb that prints as it reads (`remote logs`, `remote chat`) used to
/// answer `--json` with an envelope that named the job or the agent and held
/// none of what was printed: the same defect as public issue #20, where
/// `cluster controller logs --json` left the log's lines out. The stream still
/// goes where it went; this keeps the pieces for the one document at the end.
///
/// `@unchecked Sendable` is justified: the only mutable state is guarded by
/// `lock` on every path, and the type exposes no way to reach it unguarded.
/// The stream's callback is `@Sendable` and has to accumulate somewhere.
final class StreamedOutput: @unchecked Sendable {

    private let lock = NSLock()
    private var kept: [String] = []
    private var total = 0
    private let limit: Int

    /// Keep at most the last `limit` pieces. A long job's log has no bound,
    /// and an envelope must.
    init(keepingLast limit: Int = .max) {
        self.limit = max(1, limit)
    }

    func append(_ piece: String) {
        lock.withLock {
            total += 1
            kept.append(piece)
            if kept.count > limit { kept.removeFirst(kept.count - limit) }
        }
    }

    /// The pieces kept, oldest first, and how many arrived in all.
    var snapshot: (pieces: [String], total: Int) {
        lock.withLock { (kept, total) }
    }
}
