import Foundation
import Testing

@testable import ExperimentKit

/// A token save that the Keychain refuses is said, and is not dropped.
///
/// Before this, `persistToken()` and `setStoredToken(_:for:)` saved with
/// `try?`: the connection answered "connected" on the token in memory, and the
/// token was gone at the next launch with nothing said. Every store here is
/// handed a Keychain in memory, so no test goes near the real one.
@MainActor @Suite(.serialized)
struct ClusterTokenSaveTests {

    private func freshDefaults(_ name: String) throws -> UserDefaults {
        let suite = "steerlab.tests.token-save.\(name)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    private static let refusedA =
        "This Mac's Keychain refused to keep the token for Cluster A "
        + "(Keychain status -25308), so it is not stored."
    private static let inUse =
        " It is in use until another site is selected or SteerLab quits, "
        + "and Connect tries the save again."

    @Test func aTokenTheKeychainRefusesIsSaidAndIsStillUsed() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("refused"), keychain: memory.keychain)
        let entry = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        store.activeWorkspace = .server(entry.id)
        #expect(store.tokenSaveFailure == nil)

        memory.refuseSaves(status: -25308)
        #expect(store.setStoredToken("  tok-1 \n", for: entry) == false)
        #expect(memory.item("gpu-a.invalid:8080") == nil)
        // The connection has the token; what failed is keeping it.
        #expect(store.token == "tok-1")
        let said = try #require(store.tokenSaveFailure)
        #expect(said == Self.refusedA + Self.inUse)
        #expect(!said.contains("tok-1"))

        // A second refusal is the same report, and `persistToken` says the
        // same thing as the popover's save.
        #expect(store.persistToken() == false)
        #expect(store.tokenSaveFailure == Self.refusedA + Self.inUse)

        // The Keychain takes it now: the save goes through and the report ends.
        memory.refuseSaves(status: nil)
        #expect(store.persistToken())
        #expect(memory.item("gpu-a.invalid:8080") == "tok-1")
        #expect(store.tokenSaveFailure == nil)
        #expect(store.tokenSaveFailures.isEmpty)
    }

    @Test func theReportSaysTheTokenIsInUseOnlyWhileTheStoreHoldsIt() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("held"), keychain: memory.keychain)
        let a = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        let b = store.addServer(name: "Cluster B", urlString: "http://gpu-b.invalid:8443")
        store.activeWorkspace = .server(a.id)
        memory.refuseSaves(status: -25308)

        // A site that is not the selected one: its refusal is kept under its
        // own key, the selected site reports nothing, and its token is not
        // handed to the selected connection.
        #expect(store.setStoredToken("tok-b", for: b) == false)
        #expect(store.tokenSaveFailure == nil)
        #expect(store.token.isEmpty)
        #expect(
            store.tokenSaveFailures["gpu-b.invalid:8443"]
                == .init(siteName: "Cluster B", status: -25308))

        // Selected, with no token in memory: it is not stored, and nothing
        // claims that it is in use.
        store.activeWorkspace = .server(b.id)
        #expect(
            store.tokenSaveFailure
                == "This Mac's Keychain refused to keep the token for Cluster B "
                + "(Keychain status -25308), so it is not stored.")

        // Selecting another site empties the token the store held, so A's
        // report stops saying that it is in use.
        store.activeWorkspace = .server(a.id)
        #expect(store.setStoredToken("tok-a", for: a) == false)
        #expect(store.tokenSaveFailure == Self.refusedA + Self.inUse)
        store.activeWorkspace = .server(b.id)
        store.activeWorkspace = .server(a.id)
        #expect(store.token.isEmpty)
        #expect(store.tokenSaveFailure == Self.refusedA)
    }

    /// The popover saves what its field holds, and an empty field clears the
    /// token. After a save the Keychain refused, a field filled from the
    /// Keychain alone was empty, and Connect, which the report says tries
    /// the save again, cleared the token in use. The field starts with the
    /// token in use.
    @Test func thePopoversFieldStartsWithTheTokenInUseWhereTheKeychainHoldsNone() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("field"), keychain: memory.keychain)
        let a = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        let b = store.addServer(name: "Cluster B", urlString: "http://gpu-b.invalid:8443")
        store.activeWorkspace = .server(a.id)
        memory.refuseSaves(status: -25308)
        #expect(store.setStoredToken("tok-a", for: a) == false)
        #expect(store.storedToken(for: a) == nil)
        #expect(store.editableToken(for: a) == "tok-a")

        // What the popover does on Connect: it saves its field. The token
        // stays the one in use, and the save is tried again.
        #expect(store.setStoredToken(store.editableToken(for: a), for: a) == false)
        #expect(store.token == "tok-a")
        memory.refuseSaves(status: nil)
        #expect(store.setStoredToken(store.editableToken(for: a), for: a))
        #expect(memory.item("gpu-a.invalid:8080") == "tok-a")
        #expect(store.tokenSaveFailure == nil)

        // The Keychain's token is the field's where it holds one, and a
        // server that is not the active one is never given the active one's.
        memory.seed("tok-stored", key: "gpu-a.invalid:8080")
        #expect(store.editableToken(for: a) == "tok-stored")
        #expect(store.editableToken(for: b) == "")
    }

    /// A Keychain that refuses the save can refuse the removal of the old
    /// item too, and the save does not look at whether the removal worked.
    /// The Keychain then still holds the older token. A field that put the
    /// Keychain's token first showed the older one, and Connect put it in
    /// the place of the one in use. With a refused save on record, the field
    /// starts with the token in use.
    @Test func thePopoversFieldStartsWithTheTokenInUseAfterARefusalThatKeptAnOlderOne()
        throws
    {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("older"), keychain: memory.keychain)
        let a = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        store.activeWorkspace = .server(a.id)
        #expect(store.setStoredToken("tok-old", for: a))
        memory.refuseSaves(status: -25308, keepingTheItem: true)
        #expect(store.setStoredToken("tok-new", for: a) == false)
        #expect(store.storedToken(for: a) == "tok-old")
        #expect(store.token == "tok-new")
        #expect(store.editableToken(for: a) == "tok-new")

        // What the popover does on Connect: it saves its field. The token
        // in use stays, and it is the stored one once the Keychain takes it.
        #expect(store.setStoredToken(store.editableToken(for: a), for: a) == false)
        #expect(store.token == "tok-new")
        memory.refuseSaves(status: nil)
        #expect(store.setStoredToken(store.editableToken(for: a), for: a))
        #expect(memory.item("gpu-a.invalid:8080") == "tok-new")
        #expect(store.tokenSaveFailure == nil)

        // With no refusal on record the Keychain's token stands first: one
        // the command line has stored since is newer than the app's.
        memory.seed("tok-from-the-command-line", key: "gpu-a.invalid:8080")
        #expect(store.token == "tok-new")
        #expect(store.editableToken(for: a) == "tok-from-the-command-line")
    }

    /// With no server active, the token key is the first saved server's.
    /// That server's refused save is not said while the workspace is the
    /// local one, and is said again once the server is selected.
    @Test func aSavedServersRefusalIsNotSaidInTheLocalWorkspace() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("local"), keychain: memory.keychain)
        let a = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        store.activeWorkspace = .server(a.id)
        memory.refuseSaves(status: -25308)
        #expect(store.setStoredToken("tok-a", for: a) == false)
        #expect(store.tokenSaveFailure == Self.refusedA + Self.inUse)

        store.activeWorkspace = .local
        #expect(store.tokenKey == "gpu-a.invalid:8080")
        #expect(store.tokenSaveFailure == nil)

        store.activeWorkspace = .server(a.id)
        #expect(store.tokenSaveFailure == Self.refusedA)
    }

    @Test func aRefusalWithNoStatusOrNoSiteNameSaysOnlyWhatIsKnown() {
        #expect(
            ClusterConnectionStore.tokenSaveFailureSentence(
                .init(siteName: nil, status: nil), inUse: false)
                == "This Mac's Keychain refused to keep the server token, so it is not stored.")
        #expect(
            ClusterConnectionStore.tokenSaveFailureSentence(
                .init(siteName: "  ", status: -25299), inUse: true)
                == "This Mac's Keychain refused to keep the server token "
                + "(Keychain status -25299), so it is not stored." + Self.inUse)
    }

    @Test func clearingATokenGoesThroughAndEndsTheReport() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("clear"), keychain: memory.keychain)
        let entry = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        store.activeWorkspace = .server(entry.id)
        memory.seed("older", key: "gpu-a.invalid:8080")
        memory.refuseSaves(status: -25308)
        #expect(store.setStoredToken("tok-1", for: entry) == false)
        #expect(store.tokenSaveFailure != nil)

        // A clear is a delete, which a Keychain that refuses saves still does.
        #expect(store.setStoredToken("   ", for: entry))
        #expect(memory.deletes == ["gpu-a.invalid:8080"])
        #expect(memory.item("gpu-a.invalid:8080") == nil)
        #expect(store.token.isEmpty)
        #expect(store.tokenSaveFailure == nil)
    }

    @Test func removingASiteDeletesItsTokenThereAndEndsItsReport() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("remove"), keychain: memory.keychain)
        let entry = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        memory.seed("older", key: "gpu-a.invalid:8080")
        #expect(store.storedToken(for: entry) == "older")
        memory.refuseSaves(status: -25308)
        #expect(store.setStoredToken("tok-1", for: entry) == false)
        #expect(store.tokenSaveFailures["gpu-a.invalid:8080"] != nil)

        store.removeServer(id: entry.id)
        #expect(memory.deletes == ["gpu-a.invalid:8080"])
        #expect(memory.item("gpu-a.invalid:8080") == nil)
        #expect(store.tokenSaveFailures.isEmpty)
    }

    @Test func theHuggingFaceTokenUsesTheSameKeychain() throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("hf"), keychain: memory.keychain)
        let entry = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        #expect(store.setStoredHFToken(" hf-1 ", for: entry))
        #expect(memory.item("gpu-a.invalid:8080.hf") == "hf-1")
        #expect(store.storedHFToken(for: entry) == "hf-1")
        memory.refuseSaves(status: -25308)
        #expect(store.setStoredHFToken("hf-2", for: entry) == false)
        // A save removes the old item before it adds the new one, so a
        // refused save leaves none.
        #expect(store.storedHFToken(for: entry) == nil)
        // The bearer token's report is its own: this one answers to its caller.
        #expect(store.tokenSaveFailures.isEmpty)
        #expect(store.setStoredHFToken("", for: entry))
        #expect(memory.deletes == ["gpu-a.invalid:8080.hf"])
    }

    @Test func aConnectThatAuthenticatesSaysConnectedAndReportsTheRefusedSave() async throws {
        let memory = MemoryTokenKeychain()
        let store = clusterStore(
            defaults: try freshDefaults("connect"), keychain: memory.keychain)
        let entry = store.addServer(name: "Cluster A", urlString: "http://gpu-a.invalid:8080")
        store.activeWorkspace = .server(entry.id)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [AnsweringServerProtocol.self]
        let session = URLSession(configuration: configuration)
        store.clientSessionOverride = session
        defer { session.invalidateAndCancel() }

        // The token comes from the Keychain the store was handed.
        memory.seed("tok-stored", key: "gpu-a.invalid:8080")
        memory.refuseSaves(status: -25308)
        #expect(await store.connect())
        #expect(store.token == "tok-stored")
        // The connection succeeded, and its own sentence is unchanged.
        #expect(store.status == "connected")
        #expect(store.lastConnectFailure == nil)
        #expect(store.tokenSaveFailure == Self.refusedA + Self.inUse)

        // The next connect saves what the store holds then, and where that
        // goes through the report ends.
        store.token = "tok-newer"
        memory.refuseSaves(status: nil)
        #expect(await store.connect())
        #expect(store.status == "connected")
        #expect(store.tokenSaveFailure == nil)
        #expect(memory.item("gpu-a.invalid:8080") == "tok-newer")
    }
}

/// Answers every request with one body that each handshake route can read.
private final class AnsweringServerProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        let response = HTTPURLResponse(
            url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let body = Data(
            (#"{"root":"/srv/ws","serverVersion":"fixture","models":[],"isBusy":false,"#
                + #""loadedModels":[],"jobs":[],"variants":[]}"#).utf8)
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}
