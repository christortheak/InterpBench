import Foundation

// =============================================================================
// Which profile field declares which environment variable, and what a profile
// may add of its own (public issue #18).
//
// `ClusterEnvironmentRenderer` writes a fixed set of `export` lines, each from
// one profile field. Two things need that mapping as DATA rather than as the
// renderer's control flow:
//
//   * the difference between an installed environment file and the profile's
//     render names, for every variable the site sets and the profile does not,
//     the field that would declare it;
//   * `environment.extraExports` — the field for variables no other field
//     declares — refuses a name the renderer already writes, and says which
//     field to set instead. Two writers of one variable would let the later
//     line silently override the profile's own.
//
// The table is pinned to the renderer by test (every key any committed fixture
// renders is in it) and to the Python engine by a committed golden
// (`prompts/fixtures/cluster-site-profile/declared-variables.golden.txt`).
// =============================================================================

extension ClusterEnvironmentRenderer {

    /// Every variable the renderer can write, with the profile field (as its
    /// JSON path) that declares it. Ordered as the renderer emits them.
    ///
    /// A field named here is where a researcher states the fact. Two entries
    /// are DERIVED rather than authored (`STEERLAB_SERVER_PROFILE`,
    /// `STEERLAB_EXECUTOR`): they follow from whether the site has a
    /// scheduler, so that is the field they name.
    ///
    /// BEFORE ADDING A NAME HERE: `environment.extraExports` refuses, when a
    /// profile is decoded, any name in this table. A stored profile that
    /// already carries the new name in `extraExports` — which is what the
    /// documentation tells a researcher to do with a variable that has no
    /// field yet — would stop decoding and appear under `unreadableFiles`.
    /// The release that gives a variable its own field must therefore migrate
    /// such an entry into that field when the profile is read (and say so in
    /// the changelog). The same holds for the Python engine's
    /// `DECLARED_VARIABLES`.
    public static let declaredVariables: [(variable: String, field: String)] = [
        ("STEERLAB_PREFIX", "environment.envPrefix"),
        ("PATH", "environment.envPrefix"),
        ("STEERLAB_SERVER_PROFILE", "scheduler.kind"),
        ("STEERLAB_EXECUTOR", "scheduler.kind"),
        ("STEERLAB_ROOT", "constraints.storageRoots.workspace"),
        ("STEERLAB_RUN_ROOT", "constraints.storageRoots.run"),
        ("STEERLAB_METADATA_ROOT", "constraints.storageRoots.metadata"),
        ("STEERLAB_METADATA_REQUIRES_LOCAL_FS",
         "constraints.storage.metadataRequiresLocalFilesystem"),
        ("STEERLAB_ARCHIVE_ROOT", "constraints.storageRoots.archive"),
        ("STEERLAB_ASSET_ROOT", "constraints.storageRoots.asset"),
        ("STEERLAB_NODE_CACHE_ROOT", "constraints.storageRoots.nodeCache"),
        ("STEERLAB_LENS_LIBRARY_ROOT", "constraints.storageRoots.lensLibrary"),
        ("STEERLAB_SLURM_PARTITION", "scheduler.slurm.defaultPartition"),
        ("STEERLAB_SLURM_GRES", "scheduler.slurm.defaultGres"),
        ("STEERLAB_SLURM_SCRATCH_GRES", "constraints.storage.nodeScratchGres"),
        ("STEERLAB_SLURM_WALLTIME", "scheduler.slurm.jobDefaults.walltime"),
        ("STEERLAB_SLURM_MEMORY", "scheduler.slurm.jobDefaults.memory"),
        ("STEERLAB_SLURM_ACCOUNT", "scheduler.slurm.account"),
        ("STEERLAB_SLURM_GPU_TYPES", "scheduler.slurm.gpus"),
        ("STEERLAB_SLURM_GPU_VRAM", "scheduler.slurm.gpus"),
        ("STEERLAB_SLURM_QOS", "scheduler.slurm.qos"),
        ("STEERLAB_SLURM_CONSTRAINT", "scheduler.slurm.constraints"),
        ("STEERLAB_SLURM_RESERVATION", "scheduler.slurm.reservation"),
        ("STEERLAB_SLURM_EXTRA_SBATCH", "scheduler.slurm.extraSbatch"),
        ("STEERLAB_SLURM_REQUIRED_HEADERS", "scheduler.slurm.requiredHeaders"),
        ("STEERLAB_SLURM_CPUS_PER_TASK", "scheduler.slurm.jobDefaults.cpusPerTask"),
        ("STEERLAB_SLURM_SIGNAL_SECONDS", "scheduler.slurm.interruption.signalSeconds"),
        ("STEERLAB_SLURM_SIGNAL_TARGET", "scheduler.slurm.interruption.signalTarget"),
        ("STEERLAB_SLURM_EXPORT_MODE", "scheduler.slurm.interruption.exportMode"),
        ("STEERLAB_SLURM_SBATCH", "scheduler.slurm.commands.submit"),
        ("STEERLAB_SLURM_SACCT", "scheduler.slurm.commands.accounting"),
        ("STEERLAB_SLURM_SQUEUE", "scheduler.slurm.commands.query"),
        ("STEERLAB_SLURM_SCANCEL", "scheduler.slurm.commands.cancel"),
        ("STEERLAB_SLURM_REQUEUE", "scheduler.slurm.interruption.requeue"),
        ("STEERLAB_AUTO_RESUBMIT", "scheduler.slurm.interruption.autoResubmit"),
        ("STEERLAB_AUTO_RESUBMIT_LIMIT", "scheduler.slurm.interruption.autoResubmitLimit"),
        ("STEERLAB_PURGE_DAYS", "constraints.purgeDays"),
        ("STEERLAB_PURGE_WARN_DAYS", "constraints.purgeWarnDays"),
        ("HF_HOME", "constraints.storageRoots.hfCache"),
        ("HF_HUB_OFFLINE", "constraints.storage.hubOfflineMode"),
        ("STEERLAB_COMPUTE_EGRESS", "constraints.computeEgress"),
        ("STEERLAB_PRESTAGE_MIN_FREE_GB", "constraints.storage.prestageMinFreeGB"),
        ("STEERLAB_NODE_STAGE_DIR", "constraints.storage.nodeStageDirTemplate"),
        ("STEERLAB_NODE_SCRATCH_PURGED_BY_SCHEDULER",
         "constraints.storage.nodeScratchPurgedByScheduler"),
        ("STEERLAB_MODULES", "environment.modules"),
        ("STEERLAB_CONDA_SH", "environment.condaProfileScript"),
        ("STEERLAB_CONDA_ENV", "environment.condaEnvName"),
        ("STEERLAB_VENV", "environment.venvPath"),
        ("STEERLAB_PYTHON", "environment.pythonExecutable"),
        ("STEERLAB_MAINTENANCE_CALENDAR", "policy.maintenance.calendarPath"),
        ("STEERLAB_TRANSFER_METHOD", "policy.transferMethod"),
        ("STEERLAB_HOUSEKEEPING_SCAN_CAP", "constraints.storage.scanFileCap"),
        ("STEERLAB_HOUSEKEEPING_ROLES", "constraints.storage.scannedRoles"),
        ("STEERLAB_FREE_SPACE_WARN_GB", "constraints.storage.freeSpaceWarnGB"),
        ("STEERLAB_FREE_SPACE_FAIL_GB", "constraints.storage.freeSpaceFailGB"),
        ("STEERLAB_CALENDAR_STALE_DAYS", "constraints.storage.calendarStaleDays"),
        ("STEERLAB_QUOTA_COMMAND", "constraints.storage.quotaCommand"),
        ("STEERLAB_EXTERNAL_SERVICE_EGRESS", "policy.externalServiceEgress"),
        ("STEERLAB_LOGIN_NODE_PATTERNS", "policy.loginNodes.hostnamePatterns"),
        ("STEERLAB_LOGIN_NODE_ALLOW_COMPUTE", "policy.loginNodes.allowCompute"),
        ("STEERLAB_LOGIN_NODE_REQUIRE_ALLOCATION", "policy.loginNodes.requireAllocation"),
        ("STEERLAB_CONTROLLER_PORT", "scheduler.slurm.controllerJob.port"),
        ("STEERLAB_SETUP_PARTITION", "scheduler.slurm.setupJob.partition"),
        ("STEERLAB_SETUP_CPUS", "scheduler.slurm.setupJob.cpusPerTask"),
        ("STEERLAB_SETUP_MEMORY", "scheduler.slurm.setupJob.memory"),
        ("STEERLAB_SETUP_WALLTIME", "scheduler.slurm.setupJob.walltime"),
        ("STEERLAB_SETUP_EXTRA_SBATCH", "scheduler.slurm.setupJob.extraSbatch"),
        ("STEERLAB_SESSION_PARTITION", "scheduler.slurm.gpuSession.partition"),
        ("STEERLAB_SESSION_CPUS", "scheduler.slurm.gpuSession.cpusPerTask"),
        ("STEERLAB_SESSION_MEMORY", "scheduler.slurm.gpuSession.memory"),
        ("STEERLAB_SESSION_WALLTIME", "scheduler.slurm.gpuSession.walltime"),
        ("STEERLAB_SESSION_GRES", "scheduler.slurm.gpuSession.gres"),
        ("STEERLAB_SESSION_EXTRA_SBATCH", "scheduler.slurm.gpuSession.extraSbatch"),
        ("STEERLAB_SESSION_DEFAULT_PORT", "scheduler.slurm.gpuSession.port"),
        ("STEERLAB_SESSION_IDLE_MINUTES", "scheduler.slurm.gpuSession.idleMinutes"),
        ("STEERLAB_SESSION_VISIBILITY_GRACE_SECONDS",
         "scheduler.slurm.accountingVisibilityGraceSeconds"),
        ("STEERLAB_AUTH_TOKEN", "environment.tokenFilePath"),
    ]

    /// The field for a variable no other field declares.
    public static let extraExportsField = "environment.extraExports"

    private static let declaringFieldByVariable: [String: String] =
        Dictionary(declaredVariables.map { ($0.variable, $0.field) }) { first, _ in first }

    /// The profile field that declares `variable`, or nil when the renderer
    /// never writes it (so it belongs in `environment.extraExports`).
    public static func declaringField(forVariable variable: String) -> String? {
        declaringFieldByVariable[variable]
    }

    /// The fragments that make a variable's NAME look like a secret WHEN AN
    /// ENVIRONMENT FILE IS SHOWN. A value under a name that contains one, in
    /// any case, is masked. The test is deliberately liberal — `KEYRING` and
    /// `AUTHOR` are caught too — because a wrongly masked value still has its
    /// name and its profile field printed, and a wrongly shown one is a leak.
    ///
    /// This is NOT the test `environment.extraExports` refuses a name by:
    /// that one is precise (`secretWord(inDeclaredName:)`), so that what a
    /// plan tells a person to declare can be declared. `CRED` is here and not
    /// there: `CREDS` is masked when shown, and the refusal rule is unchanged.
    public static let secretLikeNameFragments = [
        "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CRED", "KEY", "PASS", "PWD",
        "AUTH",
    ]

    /// The first fragment that makes `name` look like a secret, in any case;
    /// nil when it does not. For display only.
    public static func secretLikeFragment(inName name: String) -> String? {
        let upper = name.uppercased()
        return secretLikeNameFragments.first { upper.contains($0) }
    }

    /// Whether a value under `name` is masked wherever a file is shown.
    public static func isSecretLikeName(_ name: String) -> Bool {
        secretLikeFragment(inName: name) != nil
    }

    /// The words that make a name a secret's WHEN IT IS DECLARED in
    /// `environment.extraExports`. A name is refused there when one of its
    /// `_`-separated components is one of these words (or its plural), in any
    /// case — so `HF_TOKEN` and `MYSQL_PWD` are refused, and
    /// `TOKENIZERS_PARALLELISM` and `PYTHON_KEYRING_BACKEND` are not.
    public static let secretNameWords = [
        "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "KEY", "PASS", "PWD",
    ]

    /// A name that ends in one of these is an INDIRECTION — it says where a
    /// secret is kept, and is not one — and may be declared: `HF_TOKEN_PATH`.
    public static let indirectionNameSuffixes = ["_PATH", "_FILE", "_DIR"]

    /// The word that makes `name` a secret's, by the precise rule
    /// `environment.extraExports` refuses by; nil when the profile may
    /// declare it. Identical on the Python engine
    /// (`secret_word_in_declared_name`), and pinned by
    /// `extra-exports.refused.json`.
    public static func secretWord(inDeclaredName name: String) -> String? {
        let upper = name.uppercased()
        if indirectionNameSuffixes.contains(where: { upper.hasSuffix($0) }) { return nil }
        let components = Set(upper.split(separator: "_").map(String.init))
        return secretNameWords.first { components.contains($0) || components.contains($0 + "S") }
    }

    /// Shapes a VALUE can have that mark it as a credential whatever its
    /// variable is called: the prefixes common API tokens carry, a
    /// private-key header, a password or a token inside a URL, an
    /// authorization header's scheme, a token or password flag, and a long
    /// run of hexadecimal. The name test above is the rule; this is a second
    /// fence behind it, for a site that keeps a token under a name with none
    /// of the fragments. It can only mask MORE — a value that merely looks
    /// like one is hidden, and its variable and field are still named.
    static let credentialValuePatterns = [
        #"(^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"#,
        #"(^|[^A-Za-z0-9])ghp_[A-Za-z0-9]{20,}"#,
        #"(^|[^A-Za-z0-9])hf_[A-Za-z0-9]{20,}"#,
        #"(^|[^A-Za-z0-9])AKIA[0-9A-Z]{16}([^A-Za-z0-9]|$)"#,
        #"(^|[^A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}"#,
        #"-----BEGIN [A-Z ]*PRIVATE KEY-----"#,
        // `scheme://user:password@host`: a proxy or a package index. The
        // user may be empty (`redis://:password@host`).
        #"://[^/\s:@]*:[^/\s@]+@"#,
        // `scheme://<20 or more characters>@host`: a token given as the user,
        // which is how a package index or a git host takes one.
        #"://[^/\s:@]{20,}@"#,
        // `Bearer <token>` or `Basic <credentials>`: an authorization header
        // kept in a variable. The scheme as it is written in a header, as a
        // word of its own, with something after it.
        #"(^|[^A-Za-z0-9])(Bearer|Basic)[ \t]+[^\s"']"#,
        // `--token <value>`, `--password=<value>`, `--pass`, `--secret`, and
        // `--api-key`, and a flag whose last part is one of those words
        // (`--api-token`), with the value bare or inside quotes of its own
        // (`--token "value"`). A flag that goes on (`--token-file`,
        // `--password-stdin`, `--max-tokens`) is not one of them: it names
        // where a secret is, or something else.
        #"(^|[^A-Za-z0-9-])--(?i:(?:[a-z0-9]+[-_])*(?:token|password|pass|secret|api[-_]?key))(=|[ \t]+)["']?[^\s"']"#,
        // A long run of hexadecimal: a digest-shaped key.
        #"(^|[^0-9A-Fa-f])[0-9A-Fa-f]{32,}([^0-9A-Fa-f]|$)"#,
    ]

    /// A long run of base64 characters that mixes upper case, lower case, and
    /// digits: an opaque key. `/` is left out of the run so that a long path
    /// is not one, and the mix keeps a long hyphenated word from being one.
    static func holdsLongOpaqueRun(_ value: String) -> Bool {
        var remaining = value.startIndex..<value.endIndex
        while let match = value.range(
            of: #"[A-Za-z0-9+_=-]{40,}"#, options: .regularExpression, range: remaining)
        {
            let run = value[match].unicodeScalars
            let upper = run.contains { ("A"..."Z").contains($0) }
            let lower = run.contains { ("a"..."z").contains($0) }
            let digit = run.contains { ("0"..."9").contains($0) }
            if upper, lower, digit { return true }
            remaining = match.upperBound..<value.endIndex
        }
        return false
    }

    /// Whether `value` has the shape of a credential.
    public static func looksLikeCredential(_ value: String) -> Bool {
        credentialValuePatterns.contains {
            value.range(of: $0, options: .regularExpression) != nil
        } || holdsLongOpaqueRun(value)
    }

    /// Whether `value` holds a `NAME=` whose name looks like a secret — text
    /// that reads as a second assignment inside what was taken for one value.
    /// Such a value is masked whole.
    public static func holdsSecretLikeAssignment(_ value: String) -> Bool {
        var remaining = value.startIndex..<value.endIndex
        while let match = value.range(
            of: #"[A-Za-z_][A-Za-z0-9_]*="#, options: .regularExpression, range: remaining)
        {
            if isSecretLikeName(String(value[match].dropLast())) { return true }
            remaining = match.upperBound..<value.endIndex
        }
        return false
    }

    /// Whether `name` can be the left side of a shell `export NAME=value`.
    public static func isShellVariableName(_ name: String) -> Bool {
        guard let first = name.unicodeScalars.first else { return false }
        func isLetterOrUnderscore(_ scalar: Unicode.Scalar) -> Bool {
            scalar == "_" || ("A"..."Z").contains(scalar) || ("a"..."z").contains(scalar)
        }
        guard isLetterOrUnderscore(first) else { return false }
        return name.unicodeScalars.allSatisfy {
            isLetterOrUnderscore($0) || ("0"..."9").contains($0)
        }
    }
}

// MARK: - environment.extraExports

extension ClusterSiteProfile {

    /// One variable a site exports that no other profile field declares
    /// (public issue #18).
    ///
    /// Without this field a hand-kept line in a site's environment file — a
    /// model-cache limit, say — could never move into the profile, so the
    /// installed file and the profile's render would differ for good.
    public struct ExtraExport: Codable, Sendable, Equatable, Hashable {
        public var name: String
        /// The value, as one line of text. By default it is written inside
        /// DOUBLE quotes, like every path the profile declares: `$HOME` and
        /// `$(…)` expand when the site sources the file.
        public var value: String
        /// True writes the value inside SINGLE quotes instead, so it reaches
        /// its reader exactly as written, `$` included. Absent means false.
        public var literal: Bool?

        public init(name: String, value: String, literal: Bool? = nil) {
            self.name = name
            self.value = value
            self.literal = literal
        }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            name = try container.decode(String.self, forKey: .name)
            value = try container.decode(String.self, forKey: .value)
            literal = try container.decodeIfPresent(Bool.self, forKey: .literal)
        }
    }

    /// Why an `environment.extraExports` list is refused: a stable code, what
    /// was found, and a repair that can be carried out as written.
    public struct ExtraExportRefusal: Error, LocalizedError, Sendable, Equatable {
        public var code: String
        public var reason: String
        public var repairAction: String

        public var errorDescription: String? { "\(reason) \(repairAction)" }
    }

    /// The first reason `exports` cannot be rendered, or nil when every entry
    /// can. Checked on decode (a profile that fails never becomes a site) and
    /// again by the renderer, which writes none of a refused list.
    ///
    /// Order of the checks, per entry: the name's shape, then a name another
    /// field declares (the most useful thing to be told), then a secret-like
    /// name, then a repeated name, then a value that is not one line.
    public static func extraExportRefusal(_ exports: [ExtraExport]) -> ExtraExportRefusal? {
        let field = ClusterEnvironmentRenderer.extraExportsField
        var seen: Set<String> = []
        for export in exports {
            let name = export.name
            guard ClusterEnvironmentRenderer.isShellVariableName(name) else {
                return ExtraExportRefusal(
                    code: "extraExportNameInvalid",
                    reason: "\(field) names '\(name)', which is not a shell variable name.",
                    repairAction: "Rename it using letters, digits, and underscores only, "
                        + "not starting with a digit.")
            }
            if let declaring = ClusterEnvironmentRenderer.declaringField(forVariable: name) {
                return ExtraExportRefusal(
                    code: "extraExportNameDeclared",
                    reason: "\(field) names '\(name)', which the profile already declares "
                        + "as \(declaring).",
                    repairAction: "Set \(declaring) instead, and remove the entry.")
            }
            if let word = ClusterEnvironmentRenderer.secretWord(inDeclaredName: name) {
                return ExtraExportRefusal(
                    code: "extraExportNameSecret",
                    reason: "\(field) names '\(name)', which looks like a secret (the name "
                        + "contains \(word)). A secret never goes in the profile or in "
                        + "the environment file.",
                    repairAction: "Remove the entry, and keep the value in a file on the "
                        + "site that only your account can read. A variable that says where "
                        + "that file is may be declared: give it a name that ends in _PATH, "
                        + "_FILE, or _DIR.")
            }
            guard seen.insert(name).inserted else {
                return ExtraExportRefusal(
                    code: "extraExportNameRepeated",
                    reason: "\(field) names '\(name)' more than once.",
                    repairAction: "Keep one entry for it.")
            }
            if export.value.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) {
                return ExtraExportRefusal(
                    code: "extraExportValueInvalid",
                    reason: "\(field) gives '\(name)' a value with a line break or a control "
                        + "character, which an environment file cannot carry.",
                    repairAction: "Write the value on one line.")
            }
        }
        return nil
    }
}
