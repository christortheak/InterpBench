import Foundation
import Testing

@testable import ExperimentKit

/// The commit a code checkout is at, read from its `.git` files. The first
/// launch after an update compares it with the commit the app was built
/// from, so that a checkout already at the release is not told to move.
@Suite struct CheckoutRevisionTests {

    private let commit = "06f928bcf5d114e8612c9de2f74e8693173d10a1"
    private let other = "db56e646afdd83893f12df428b15dd46b9feae80"

    private func scratch() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-head-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func write(_ text: String, _ url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    @Test func aBranchIsReadFromItsLooseRef() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        try write("ref: refs/heads/main\n", root.appending(path: ".git/HEAD"))
        try write(commit + "\n", root.appending(path: ".git/refs/heads/main"))
        // A stale entry in packed-refs loses to the loose ref, as in git.
        try write(
            "# pack-refs with: peeled fully-peeled sorted\n\(other) refs/heads/main\n",
            root.appending(path: ".git/packed-refs"))
        #expect(CheckoutRevision.head(of: root) == commit)
    }

    @Test func aBranchIsReadFromPackedRefs() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        try write("ref: refs/heads/main\n", root.appending(path: ".git/HEAD"))
        try write(
            "# pack-refs with: peeled fully-peeled sorted\n"
                + "\(other) refs/heads/main-old\n\(commit) refs/heads/main\n"
                + "\(other) refs/tags/v0.9.25\n^\(commit)\n",
            root.appending(path: ".git/packed-refs"))
        #expect(CheckoutRevision.head(of: root) == commit)
    }

    @Test func aDetachedHeadIsTheCommitItself() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(commit.uppercased() + "\n", root.appending(path: ".git/HEAD"))
        #expect(CheckoutRevision.head(of: root) == commit)
    }

    /// A linked worktree: `.git` is a file that names the worktree's own git
    /// folder, whose branches live in the folder `commondir` names.
    @Test func aLinkedWorktreeFollowsItsGitFileAndCommonFolder() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        let main = root.appending(component: "main")
        let tree = root.appending(component: "tree")
        try write(other + "\n", main.appending(path: ".git/refs/heads/main"))
        try write(commit + "\n", main.appending(path: ".git/refs/heads/topic"))
        try write("ref: refs/heads/topic\n", main.appending(path: ".git/worktrees/tree/HEAD"))
        try write("../..\n", main.appending(path: ".git/worktrees/tree/commondir"))
        try write(
            "gitdir: \(main.appending(path: ".git/worktrees/tree").path)\n",
            tree.appending(component: ".git"))
        #expect(CheckoutRevision.head(of: tree) == commit)
    }

    /// What cannot be read answers nil, never a guess.
    @Test func whatCannotBeReadIsNil() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        // No `.git` at all (a source archive).
        #expect(CheckoutRevision.head(of: root) == nil)
        // A branch with no ref anywhere (a repository with no commit yet).
        try write("ref: refs/heads/main\n", root.appending(path: ".git/HEAD"))
        #expect(CheckoutRevision.head(of: root) == nil)
        // A ref that would lead out of the git folder is not followed, though
        // a file with a commit's name in it is there to be found.
        try FileManager.default.createDirectory(
            at: root.appending(path: ".git/refs"), withIntermediateDirectories: true)
        try write("ref: refs/../../outside\n", root.appending(path: ".git/HEAD"))
        try write(commit + "\n", root.appending(component: "outside"))
        #expect(
            (try? String(contentsOf: root.appending(path: ".git/refs/../../outside"), encoding: .utf8))
                == commit + "\n")
        #expect(CheckoutRevision.head(of: root) == nil)
        // Something that is not a ref or an object name.
        try write("not a head\n", root.appending(path: ".git/HEAD"))
        #expect(CheckoutRevision.head(of: root) == nil)
        try write("ref: HEAD\n", root.appending(path: ".git/HEAD"))
        #expect(CheckoutRevision.head(of: root) == nil)
    }

    @Test func aShortRevisionMatchesTheCommitItAbbreviates() {
        #expect(CheckoutRevision.matches(head: commit, revision: "06f928bc"))
        #expect(CheckoutRevision.matches(head: commit, revision: "06F928BC"))
        #expect(CheckoutRevision.matches(head: commit, revision: commit))
        #expect(!CheckoutRevision.matches(head: commit, revision: "db56e646"))
        // Too short to name a commit, or not an object name: no match.
        #expect(!CheckoutRevision.matches(head: commit, revision: "06f9"))
        #expect(!CheckoutRevision.matches(head: commit, revision: ""))
        #expect(!CheckoutRevision.matches(head: commit, revision: "unknown"))
    }
}
