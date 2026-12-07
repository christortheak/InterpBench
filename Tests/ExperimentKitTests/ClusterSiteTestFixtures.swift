import Foundation

@testable import ExperimentKit

// =============================================================================
// Hermetic site-registry fixtures.
//
// The canonical registry is `~/SteerLab/Sites/cluster-sites` — a directory in
// the researcher's own git repository. NO test may go near it, so every test
// registry here is a fresh temp directory, with its per-machine sidecars
// (runtime cache, legacy fallback) beside it rather than in Application
// Support. `ClusterSiteRepository` derives those sidecars from any
// non-canonical directory, so naming the directory is the whole ceremony.
// =============================================================================

/// A registry in a fresh temp directory. `legacyRegistryData` seeds the
/// one-time UserDefaults migration; the default is "there is no legacy store".
func temporarySiteRegistry(
    _ name: String,
    legacyRegistryData: @escaping @Sendable () -> Data? = { nil }
) -> ClusterSiteRepository {
    let home = FileManager.default.temporaryDirectory
        .appending(components: "steerlab-test-sites", "\(name)-\(UUID().uuidString)")
    return ClusterSiteRepository(
        directory: home.appending(component: "cluster-sites"),
        legacyRegistryData: legacyRegistryData)
}

/// A Keychain that is a dictionary in this process.
///
/// The store's own `ClusterTokenStore` calls go to the login Keychain of
/// whoever runs the suite, under keys a test picks (`127.0.0.1:8080` is a
/// key a person may really have). So every store a test builds is handed one
/// of these: a test's save, read, and delete touch nothing outside it. A
/// save can be told to fail, with the status the Keychain would give. A save
/// that fails leaves no item under the key, as `ClusterTokenStore.save` does:
/// it removes the old item before it adds the new one. That save does not
/// look at whether the removal worked, so a Keychain that refuses both
/// leaves the old item where it was, and a test can ask for that too.
final class MemoryTokenKeychain: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String: String] = [:]
    private var refusal: Int?
    private var refusalKeepsTheItem = false
    private var removed: [String] = []

    /// What a store is handed.
    var keychain: ClusterTokenKeychain {
        ClusterTokenKeychain(
            load: { [self] key in lock.withLock { items[key] } },
            save: { [self] token, key in
                try lock.withLock {
                    if let refusal {
                        if !refusalKeepsTheItem { items[key] = nil }
                        throw ClusterClient.ClientError.badResponse(
                            refusal, "could not save token")
                    }
                    items[key] = token
                }
            },
            delete: { [self] key in
                lock.withLock {
                    items[key] = nil
                    removed.append(key)
                }
            })
    }

    /// Every save from now on fails with this status; nil lets saves through.
    /// `keepingTheItem`: the removal of the old item is refused as well, so
    /// the old item stays.
    func refuseSaves(status: Int?, keepingTheItem: Bool = false) {
        lock.withLock {
            refusal = status
            refusalKeepsTheItem = keepingTheItem
        }
    }

    func item(_ key: String) -> String? { lock.withLock { items[key] } }

    func seed(_ token: String, key: String) { lock.withLock { items[key] = token } }

    /// The keys a delete was asked for, in order.
    var deletes: [String] { lock.withLock { removed } }
}

/// A `ClusterConnectionStore` whose site registry is a temp directory that
/// TRAVELS WITH ITS DEFAULTS SUITE — so a second store built from the same
/// suite is a relaunch of the same app (it re-reads the same registry), and a
/// suite whose persistent domain was just cleared gets a brand-new one.
///
/// The legacy-migration source is that same suite, which is how the tests that
/// seed `SteerLabClusterServers` still exercise the migration.
///
/// Its Keychain is in memory (`MemoryTokenKeychain`), a new and empty one for
/// each store unless the test hands one in.
@MainActor
func clusterStore(
    defaults: UserDefaults,
    keychain: ClusterTokenKeychain = MemoryTokenKeychain().keychain
) -> ClusterConnectionStore {
    let key = "SteerLabTestSitesHome"
    let home: URL
    if let path = defaults.string(forKey: key) {
        home = URL(filePath: path)
    } else {
        home = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-test-sites", UUID().uuidString)
        defaults.set(home.path, forKey: key)
    }
    // Captured eagerly: `UserDefaults` is not `Sendable`, and the migration
    // reads the legacy payload once, at construction.
    let legacyPayload = defaults.data(forKey: ClusterConnectionStore.serversDefaultsKey)
    return ClusterConnectionStore(
        defaults: defaults,
        siteRegistry: ClusterSiteRepository(
            directory: home.appending(component: "cluster-sites"),
            legacyRegistryData: { legacyPayload }),
        keychain: keychain)
}

/// A complete, FICTIONAL cluster site for tests that need a rich SSH profile.
///
/// Until WP5 Step 12 these tests reached for the shipped institutional preset —
/// the one profile in the tree that had a real host, a partition list, a GPU
/// inventory, and a purge window, which is exactly the shape registry,
/// persistence, editor, and sharding tests need. §4.2 (DECIDED 2026-08-17)
/// moved real site configuration out of the repo, so the SHAPE is declared
/// here instead and the institution is not. Nothing about these tests' meaning
/// changed: they were never about that cluster, only about a fully populated
/// SSH site.
///
/// Values are deliberately the fictional-fixture vocabulary already used by
/// `prompts/fixtures/cluster-site-profile/` (`slurm.example.edu`, `gpu_p`,
/// A100/H100/L4), so a reader moving between the committed cross-engine
/// fixtures and these tests sees one worked example, not two.
extension ClusterSiteProfile {

    /// A fully populated SSH site: daemon-in-a-job topology, four partitions,
    /// a three-type GPU inventory with VRAM, a default gres and partition, a
    /// purge window, and declared compute egress. No storage roots — those are
    /// per-account, and their absence is what several tests are about.
    static var exampleCluster: ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Example HPC",
            notes: """
                FICTIONAL test site. Login/submit nodes are edit-and-submit only, so \
                the controller runs as a 1-core batch job and the tunnel forwards to \
                the node it lands on via serverd.host. accountRequired is left false; \
                flip it (and set the account) if sbatch rejects submissions without \
                --account. Storage roots are per-account and filled after first login.
                """,
            transport: .ssh(
                host: "slurm.example.edu", proxyJump: nil, remotePort: 8080,
                vpnExpected: true),
            topology: .daemonInJob,
            scheduler: .slurm(
                SlurmSiteData(
                    partitions: [
                        SlurmSiteData.PartitionInfo(name: "gpu_p", maxWalltimeHours: 168),
                        SlurmSiteData.PartitionInfo(name: "gpu_long_p", maxWalltimeHours: 720),
                        SlurmSiteData.PartitionInfo(name: "batch", maxWalltimeHours: 168),
                        SlurmSiteData.PartitionInfo(name: "inter_p", maxWalltimeHours: 48),
                    ],
                    gpuTypes: ["A100", "H100", "L4"],
                    gpuVRAMGB: ["A100": 80, "H100": 80, "L4": 24],
                    defaultGres: "gpu:A100:1",
                    defaultPartition: "gpu_p",
                    accountRequired: false,
                    account: nil,
                    billedAllocations: false)),
            constraints: SiteConstraints(
                computeEgress: .yes,
                storageRoots: [:],
                purgeDays: 30,
                purgeWarnDays: 20,
                maintenanceSource: nil))
    }
}
