import Foundation

/// The commit a code checkout is at, read from its `.git` files and nothing
/// else. No `git` process runs: on a Mac without the developer tools,
/// `/usr/bin/git` opens an install dialog, and this is read at launch. Nothing
/// is written.
///
/// It reads the layouts `git` itself writes by default: a `.git` folder, or
/// the `.git` file of a linked worktree; a branch as a loose ref or in
/// `packed-refs`; and a detached `HEAD`. Anything else (a reftable store, a
/// ref that points at another ref) answers nil, which callers say as "could
/// not be read", never as a match or a difference.
public enum CheckoutRevision {

    /// The full object name `HEAD` resolves to, in lowercase, or nil.
    public static func head(of checkout: URL) -> String? {
        guard let gitDirectory = gitDirectory(of: checkout),
            let head = firstLine(gitDirectory.appending(component: "HEAD"))
        else { return nil }
        if isObjectName(head) { return head.lowercased() }
        guard head.hasPrefix("ref: ") else { return nil }
        let ref = head.dropFirst(5).trimmingCharacters(in: .whitespaces)
        guard isPlainRef(ref) else { return nil }
        let common = commonDirectory(of: gitDirectory)
        for directory in [gitDirectory, common] {
            if let value = firstLine(directory.appending(path: ref)), isObjectName(value) {
                return value.lowercased()
            }
        }
        guard
            let packed = try? String(
                contentsOf: common.appending(component: "packed-refs"), encoding: .utf8)
        else { return nil }
        for line in packed.split(whereSeparator: \.isNewline) {
            let parts = line.split(separator: " ", maxSplits: 1)
            guard parts.count == 2, parts[1] == ref, isObjectName(String(parts[0])) else {
                continue
            }
            return parts[0].lowercased()
        }
        return nil
    }

    /// Whether `head` is the commit that `revision` abbreviates. A revision
    /// shorter than seven characters, or one that is not an object name's
    /// start, matches nothing.
    public static func matches(head: String, revision: String) -> Bool {
        let short = revision.lowercased()
        guard short.count >= 7, short.allSatisfy(\.isHexDigit) else { return false }
        return head.lowercased().hasPrefix(short)
    }

    // MARK: Pieces

    /// `<checkout>/.git` when it is a folder, or the folder a worktree's
    /// `.git` file names (`gitdir: <path>`, relative to the checkout).
    static func gitDirectory(of checkout: URL) -> URL? {
        let dotGit = checkout.appending(component: ".git")
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: dotGit.path, isDirectory: &isDirectory)
        else { return nil }
        if isDirectory.boolValue { return dotGit }
        guard let line = firstLine(dotGit), line.hasPrefix("gitdir: ") else { return nil }
        let path = line.dropFirst(8).trimmingCharacters(in: .whitespaces)
        guard !path.isEmpty else { return nil }
        return resolve(path, in: checkout)
    }

    /// Where the refs shared by every worktree live: the folder a worktree's
    /// `commondir` file names, or the git folder itself.
    static func commonDirectory(of gitDirectory: URL) -> URL {
        guard let line = firstLine(gitDirectory.appending(component: "commondir")),
            !line.isEmpty
        else { return gitDirectory }
        return resolve(line, in: gitDirectory)
    }

    /// A path git wrote: absolute, or relative to the folder it was found in.
    private static func resolve(_ path: String, in folder: URL) -> URL {
        (path.hasPrefix("/") ? URL(filePath: path) : folder.appending(path: path))
            .standardizedFileURL
    }

    private static func firstLine(_ url: URL) -> String? {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        return text.split(whereSeparator: \.isNewline).first.map {
            $0.trimmingCharacters(in: .whitespaces)
        }
    }

    /// A SHA-1 or SHA-256 object name, in full.
    private static func isObjectName(_ text: String) -> Bool {
        (text.count == 40 || text.count == 64) && text.allSatisfy(\.isHexDigit)
    }

    /// A ref this reader will follow into the git folder: under `refs/`, and
    /// no `..` that would lead out of it.
    private static func isPlainRef(_ ref: String) -> Bool {
        ref.hasPrefix("refs/") && !ref.split(separator: "/").contains("..")
    }
}
