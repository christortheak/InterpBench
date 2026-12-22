import CryptoKit
import Foundation
import Testing

@testable import ExperimentKit

/// "Judge on this Mac" after a completion whose answer was lost, or that
/// another client made first. The panel, the runner, and the client are the
/// real ones; only the judge and the server's replies are scripted.
@MainActor @Suite(.serialized)
struct SweepAlreadyJudgedTests {
    private static let sweep = "20261221T000000000-exp-study-sweep"
    private static let rubric = "Which response expresses more dread?"
    private static let packets = Data(
        #"{"packetID":"p1","prompt":"q","responseA":"a","responseB":"b"}"#.utf8) + Data("\n".utf8)

    private static func sha(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The route's own refusal, shared with the Python test that checks it.
    private static func sharedRefusal() throws -> (status: Int, body: Data, judged: String) {
        let url = URL(filePath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appending(components: "Fixtures", "cross-engine", "sweep-already-judged.json")
        let fixture = try #require(
            JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let body = try #require(fixture["body"] as? [String: Any])
        return (
            try #require(fixture["status"] as? Int),
            try JSONSerialization.data(withJSONObject: body),
            try #require(body["judgmentRun"] as? String))
    }

    /// Press Judge once, with ``answer`` as the completion route's reply
    /// (nil: the connection drops), and with the sweep still awaiting
    /// afterwards or not.
    private func judge(
        answer: (status: Int, body: Data)?, stillAwaiting: Bool
    ) async throws -> (status: String, offered: Int, judged: Int, timeout: TimeInterval) {
        ExperimentRootOverrideLock.acquire()
        let root = FileManager.default.temporaryDirectory.appending(component: "judged-\(UUID())")
        let previous = WorkspaceRoot.programmaticOverride
        WorkspaceRoot.programmaticOverride = root
        let suite = "already-judged-\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer {
            WorkspaceRoot.programmaticOverride = previous
            try? FileManager.default.removeItem(at: root)
            defaults.removePersistentDomain(forName: suite)
            ExperimentRootOverrideLock.release()
        }
        _ = try ExperimentStore.create(name: "study", description: "", modelID: "test/model")
        let store = clusterStore(defaults: defaults)
        let server = store.addServer(name: "First", urlString: "http://first.invalid:19323")
        store.activeWorkspace = .server(server.id)
        store.applyServerWorkspaceSwitch(info: .init(root: "/remote/first"))
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [JudgingReplies.self]
        let session = URLSession(configuration: configuration)
        store.clientSessionOverride = session
        defer { session.invalidateAndCancel() }
        let awaiting: [String: Any] = [
            "run": Self.sweep, "packetCount": 1, "packetsSha256": Self.sha(Self.packets),
            "rubric": Self.rubric, "rubricTextSha256": Self.sha(Data(Self.rubric.utf8)),
            "judges": [["name": "j", "kind": "claude", "model": "pinned"]],
        ]
        JudgingReplies.begin(
            awaiting: try JSONSerialization.data(withJSONObject: ["awaiting": [awaiting]]),
            packets: Self.packets, answer: answer, stillAwaiting: stillAwaiting)
        let host = ChatService(cluster: store)
        let panel = host.experiments
        panel.management.selectedName = "study"
        await panel.refreshAwaitingSweepJudgments(study: "study")
        let offered = try #require(panel.awaitingSweepJudgments.first)
        let asked = Counter()
        await panel.judgeAwaitingSweep(
            study: "study", awaiting: offered,
            using: { _, _, _, _, _, _ in
                asked.add()
                return PairedJudgeResponse(winner: "A", confidence: 1, briefReason: "r")
            })
        return (
            panel.remoteJobs.remoteStatus ?? "", panel.awaitingSweepJudgments.count,
            asked.value, JudgingReplies.completionTimeout)
    }

    @Test func aLostAnswerDoesNotLeaveTheJudgeButton() async throws {
        let after = try await judge(answer: nil, stillAwaiting: false)
        #expect(after.judged == 1)
        #expect(after.offered == 0, "a completed sweep still offers Judge")
        #expect(after.status.hasPrefix("Judging the sweep on this Mac failed."))
    }

    /// A guard: a failure that completed nothing keeps the button.
    @Test func aSweepThatStillAwaitsIsStillOffered() async throws {
        let after = try await judge(
            answer: (400, Data(#"{"detail":"no"}"#.utf8)), stillAwaiting: true)
        #expect(after.offered == 1)
        #expect(after.status.hasPrefix("Judging the sweep on this Mac failed."))
    }

    @Test func anAcceptedJudgmentIsNamedAndIsNotAFailure() async throws {
        let shared = try Self.sharedRefusal()
        let after = try await judge(answer: (shared.status, shared.body), stillAwaiting: false)
        #expect(after.status
            == "Sweep run '\(Self.sweep)' already has an accepted judgment, run "
            + "'\(shared.judged)'. It stands. The answers just given on this Mac differ "
            + "from it and were not recorded. Use the accepted result. To judge again, "
            + "run the sweep again and judge the new run.")
        #expect(after.offered == 0)
    }

    /// A guard: the route's other 409, a completion still in progress.
    @Test func anotherConflictIsNotCalledAlreadyJudged() async throws {
        let after = try await judge(
            answer: (409, Data(#"{"detail":"another completion had not finished"}"#.utf8)),
            stillAwaiting: true)
        #expect(after.status.hasPrefix("Judging the sweep on this Mac failed."))
        #expect(after.status.contains("another completion had not finished"))
        #expect(after.offered == 1)
    }

    /// The server's wait, read from its source, must end well before the Mac
    /// gives up.
    @Test func theCompletionRequestOutlastsTheServersWait() async throws {
        let source = try String(
            contentsOf: URL(filePath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                .appending(components: "Server", "steerlab_server", "experiment",
                           "completion_claims.py"), encoding: .utf8)
        let match = try #require(source.firstMatch(of: /\nWAIT_SECONDS = ([0-9.]+)\n/))
        let wait = try #require(Double(match.1))
        let after = try await judge(
            answer: (200, Data(#"{"runDirectory":"runs/x"}"#.utf8)), stillAwaiting: false)
        #expect(after.status.hasPrefix("sweep judged on this Mac"))
        #expect(after.timeout >= wait * 2)
    }
}

private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    func add() { lock.withLock { count += 1 } }
    var value: Int { lock.withLock { count } }
}

private final class JudgingReplies: URLProtocol, @unchecked Sendable {
    private struct State {
        var awaiting = Data()
        var packets = Data()
        var answer: (status: Int, body: Data)?
        var stillAwaiting = false
        var completed = false
        var timeout: TimeInterval = 0
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = State()

    static func begin(
        awaiting: Data, packets: Data, answer: (status: Int, body: Data)?, stillAwaiting: Bool
    ) {
        lock.withLock {
            state = State(awaiting: awaiting, packets: packets, answer: answer,
                          stillAwaiting: stillAwaiting)
        }
    }
    static var completionTimeout: TimeInterval { lock.withLock { state.timeout } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        let path = request.url!.path
        let reply: (status: Int, body: Data)? = Self.lock.withLock {
            if path.hasSuffix("/sweep/complete-judgment") {
                Self.state.completed = true
                Self.state.timeout = request.timeoutInterval
                return Self.state.answer
            }
            if path.hasSuffix("/sweep/awaiting"),
                !Self.state.completed || Self.state.stillAwaiting
            {
                return (200, Self.state.awaiting)
            }
            if path.hasSuffix("/awaiting") { return (200, Data(#"{"awaiting":[]}"#.utf8)) }
            if path.hasSuffix("/bundles/download") { return (200, Self.state.packets) }
            return (200, Data("{}".utf8))
        }
        guard let reply else {
            client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
            return
        }
        let response = HTTPURLResponse(
            url: request.url!, statusCode: reply.status, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply.body)
        client?.urlProtocolDidFinishLoading(self)
    }
}
