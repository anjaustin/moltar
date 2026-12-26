# History rewrite and provenance (2026-12-26)

Paths written in backticks below are relative to the repository root.

On 2026-12-26 the repository history was rewritten in place with `git-filter-repo` as part of the audit remediation. This document records what changed, which pre-rewrite commit IDs map to which rewritten commit IDs, and why frozen prospective locks, pinned scripts, and immutable archive names still contain pre-rewrite hashes.

## What changed

- **Topology preserved.** All **164** original commits are retained (**0 pruned**), with the same messages, authors, committers, timestamps, and parent topology. **158** commit SHA-1 IDs changed; the **6** earliest root-ancestor commits were untouched because none of their contents changed.
- **57 large/restricted blobs removed from every commit and tag** (1,285,295,679 bytes = 1,225.75 MiB uncompressed):
  - 10 image files: `boot.img`, `vbmeta_disabled.img`, `magisk_patched-*.img`, and the `firmware_original/` and `firmware_157-7/` `.img` files.
  - 46 PyTorch `*.pt` training checkpoint blobs from the historical `evolving_v2` experiments.
  - 1 `research/qdrant` binary blob.
- **Packfile size.** Tracked Git objects repacked from roughly 856 MB to about 33 MB (`.git/objects/pack`, measured with `git count-objects -vH`).
- **Local copies are untouched.** Existing local boot/firmware files and build outputs were not deleted from the working filesystem. `.gitignore` continues to ignore `*.img` (line 348), `*.pt` (line 347), and `/research/qdrant` (line 350), so these artifacts are no longer tracked in any commit and cannot be re-added by default.
- **Identifiers redacted across all historical text blobs** (verified to have zero matches in all reachable blobs after repacking):
  - The two device Wi-Fi MAC addresses (case-insensitive; hex values masked here) → `REDACTED`
  - `[gsm.sim.preiccid_0]` property value (numeric value masked here) → `[gsm.sim.preiccid_0]: [REDACTED]`
  - The device serial number (masked here) → `<device-serial>`
  - Original author's `/Users/<author>/000/Motorola` home path (account name masked here) → `/path/to/moltar`, and remaining `/Users/<author>` paths → `/path/to`
- **Native source baselines unchanged.** For every baseline commit referenced by benchmark and study docs (`990d972`, `d92f57f`, `423240f`, `4cf4fbd`, `5613562`, `5867a15`, `cc30e69`, `de9669b`, `c4202c2`, `01a512b`, `eb11543`), the `research/memory`, `research/colbert`, `research/lcvdb`, `research/evidence`, and `research/toolchain.mk` tree objects are byte-identical before and after the rewrite. Only `archive/` content and redacted identifier files differ.

## Branch and tag reference points

The pre-rewrite commits named below are not branch tips in the rewritten repository; each maps to the rewritten commit shown. Doc-only remediation commits sit on top of these counterparts on the current branches.

| Reference before rewrite | Pre-rewrite commit | Rewritten counterpart commit | Notes |
|---|---|---|---|
| `main` and `origin/main` | `d92f57f8995d8a21e0318cc8ba2ed17a4ff4408f` | `9c641177c669e2f55d4047028c8cfe3e1f84d0f1` | Rewritten baseline of `main` |
| Local `cog-to-cogs` before rewrite | `8978374ee66e6aefbb31bbb8e5787948dd948301` | `a7f1e1f0b1992c084b8b0f498affd43bf2819753` | Rewritten pre-doc-reconciliation branch point |
| Pre-rewrite `origin/cog-to-cogs` | `dd19c79b883d853cd1c69e954cac47a35f789071` | `07fe019ca37f50358b4a7b78f9f6acd0296eba1a` | Older remote `cog-to-cogs` tip before local commits |
| Tag `pre-audit-remediation` | `43cb9a4771a6b4eea2341d3c17b104858d15dbde` | `91733b859602059a7dbc7253249fd77528a89ad1` | Local-only tag (never pushed to `origin`); rewritten target no longer contains firmware images |

## Frequently referenced commits

| Pre-rewrite | Rewritten | Pre-rewrite short | Rewritten short |
|---|---|---|---|
| `090bebbf3a407e14bad2e50ebe7cebebf98599da` | `f7f59d8b992f50d7b5ccd609ea6f53b17abb00db` | `090bebb` | `f7f59d8` |
| `1aec399ea7ac83e155ff7a976fb57caf0716939b` | `7fb796384c6ad7de5fd8ed6f21acd309a2ef0fcf` | `1aec399` | `7fb7963` |
| `449a0e8e0e1f00fc713fa5b00e9052dc861a3245` | `6854ef675c0bbcbea94259f85801d586bc084e25` | `449a0e8` | `6854ef6` |
| `43cb9a4771a6b4eea2341d3c17b104858d15dbde` | `91733b859602059a7dbc7253249fd77528a89ad1` | `43cb9a4` | `91733b8` |
| `4cf4fbdbc6e4deb3acfa93b974191ab5a10e2489` | `5825cfa9a230e1b8dc50be0ad91b212c97157f6a` | `4cf4fbd` | `5825cfa` |
| `de9669b3789053ee4640c2fa237db119d990da7c` | `2ef2a4702cc6eae94086a7cb998949281ab20805` | `de9669b` | `2ef2a47` |
| `423240ffed52bef062b9e8e1281f72b30d15e35d` | `828538d669721d6397a3e6ced22eb4355010d2d2` | `423240f` | `828538d` |
| `5613562698a7171ab50c7bcbdf697ccc9ff3402c` | `de9820f415a69ba408d51746a2d5b6ed98c5fef9` | `5613562` | `de9820f` |
| `5867a15affd6bf5049675412ce19b51108a7880c` | `a8b8009312aba7d6b08352123cd53a48e495fb60` | `5867a15` | `a8b8009` |
| `cc30e69016027a9bafcb2e1233fc6d954c2ddbf6` | `ea753fb45f78d7ab3f70cbafa73299376e88099f` | `cc30e69` | `ea753fb` |
| `d92f57f8995d8a21e0318cc8ba2ed17a4ff4408f` | `9c641177c669e2f55d4047028c8cfe3e1f84d0f1` | `d92f57f` | `9c64117` |
| `990d9723819106fffd63dc90da1aa972c6e0b17c` | `58ff4ee09684cf487049abfe9b268a8e9b1f99a1` | `990d972` | `58ff4ee` |
| `c4202c2746e1211e26c287e78c2626c933683e3a` | `c10d500fbc6a15a27bb63e6e317b872be60cde49` | `c4202c2` | `c10d500` |
| `01a512bbec566333a4f9f98f02c9fc3d6233c74d` | `f37871001975b53391355d92bbb3108a185552a0` | `01a512b` | `f378710` |
| `88756e74a2143ec5240a5c52c3bb73daf27bb62e` | `dda277c498c95e2bdb5bb2d95d44b690b351a4ce` | `88756e7` | `dda277c` |
| `bca714ef6f432d2137551dda56e38f09eb35cddf` | `512ba548ed7712b628d96e821124e55112311547` | `bca714e` | `512ba54` |
| `d7771abcf5bc6a26f41b8ac3ba1bd19c51d41627` | `9bf3df2a97cdcb9ac9b2e8d1446f6e65ba863eb9` | `d7771ab` | `9bf3df2` |
| `b39cc7ed956b4d6a790cf960b961823c0a6ec62b` | `6ddbcc24b1fc0a7293cddb54075f664a45b0cfd5` | `b39cc7e` | `6ddbcc2` |
| `eb11543f2c1ea265bd39bb96c89fc51f87faa5c8` | `b4b5a6e178f1d22f815ab3acc7253719adafcc78` | `eb11543` | `b4b5a6e` |
| `dd19c79b883d853cd1c69e954cac47a35f789071` | `07fe019ca37f50358b4a7b78f9f6acd0296eba1a` | `dd19c79` | `07fe019` |
| `8978374ee66e6aefbb31bbb8e5787948dd948301` | `a7f1e1f0b1992c084b8b0f498affd43bf2819753` | `8978374` | `a7f1e1f` |
| `648fdba23e939b5ebb65d8a180b87711ef52de5a` | `73f9d23a160a3d108b5f4f952375acd82a66991d` | `648fdba` | `73f9d23` |
| `f1f52f33b683fcb7b72e7714c3740aa7bf98322c` | `8918fc19c66f3ee47db9c257c0e3bd339f2c31c9` | `f1f52f3` | `8918fc1` |
| `eb9c76a041c15b9253b5f20f6e18c35146e43db4` | `919b71c7652edfbcb48a7dba5862778dd83eee59` | `eb9c76a` | `919b71c` |

## What was intentionally not modified

Prospective study locks and evidence receipts are designed to be immutable once results exist. Re-sealing them after rewriting history would change `PLAN.md`/`lock.json` bytes and break the chain into `results.json`, receipts, and SHA-256 manifests — destroying the property they were built to prove. Likewise, editing a SHA-256-pinned script would invalidate `audit.sha256`. These files are therefore left **byte-identical** and remain fully self-consistent; their pre-rewrite commit references resolve through the table below.

1. **Frozen prospective locks, plans, and pinned scripts (byte-identical):**
   - `research/cog-to-cogs/hidden-consequence/lock.json` and `research/cog-to-cogs/state-discovery/lock.json`: `base_commit` `88756e74a2143ec5240a5c52c3bb73daf27bb62e` → rewritten `dda277c498c95e2bdb5bb2d95d44b690b351a4ce` (digests of both lock files are pinned in `results.json`, `replay-39.json`, READMEs, and `predictive.sha256`).
   - `research/cog-to-cogs/language/PLAN.md` and `research/cog-to-cogs/language/lock.json`: `parent` `bca714ef6f432d2137551dda56e38f09eb35cddf` → rewritten `512ba548ed7712b628d96e821124e55112311547` (chained into `order/lock.json`, `results.json`, and receipts).
   - `research/cog-to-cogs/lfm2/evidence/PLAN.md` (`d7771ab…` → `9bf3df2a97cd…`) and `research/cog-to-cogs/lfm2/redteam/PLAN.md` (`b39cc7e` → `6ddbcc2`): pinned by SHA-256 in `record/*.json`, `audit/setup.json`, and frozen design files.
   - `bsuite` chain: `research/cog-to-cogs/bsuite_audit.py` (pinned by three manifests), `research/cog-to-cogs/bsuite_redteam/PLAN.md`, and `research/cog-to-cogs/bsuite_redteam/engineering.py` keep `01a512b` / `01a512bbec566333a4f9f98f02c9fc3d6233c74d` (rewritten `f37871001975b53391355d92bbb3108a185552a0`). Unpinned companions `bsuite_redteam/ENGINEERING.md` and `bsuite_redteam/README.md` were left matching them.
   - `predictive_audit` chain: `research/cog-to-cogs/predictive_audit/PLAN.md`, `research/cog-to-cogs/predictive_audit/PANEL.md`, `research/cog-to-cogs/predictive_audit/application.py`, and `research/cog-to-cogs/predictive_audit/local.sha256` (all pinned by `predictive_audit` manifests) plus companion `predictive_audit/ENGINEERING.md` keep `c4202c2` (rewritten `c10d500fbc6a15a27bb63e6e317b872be60cde49`).
   - `research/cog-to-cogs/verification/run.py`: `freeze()` asserts `parent == "990d9723819106fffd63dc90da1aa972c6e0b17c"` (rewritten `58ff4ee09684cf487049abfe9b268a8e9b1f99a1`), and its SHA-256 is pinned in `research/cog-to-cogs/bsuite_redteam/audit.sha256`. Offline `audit.py`, `integrity.py`, `score.py`, and live `test_reader.py` all pass on `cog-to-cogs` (`make check` there runs the 27 Python research suites). On `main` (the rewritten `d92f57f` baseline plus link reconciliation), `research/cog-to-cogs` and the later archived-script syntax repairs are not present because they were committed on `cog-to-cogs`. Running `run.py freeze` itself requires an external checkout of pre-rewrite commit `990d9723819106fffd63dc90da1aa972c6e0b17c`, which is still available in the pre-rewrite backup bundle (kept outside the repository during remediation) or any unrewritten clone.
2. **Measured provenance and integrity-pinned audit text (byte-identical):**
   - `reports/Moltar Android footprint.json` (`"head"`) and `reports/Moltar Evidence verification.json` (`"source_commit"`) record `eb11543f2c1ea265bd39bb96c89fc51f87faa5c8` — the actual checkout measured on 2026-12-20. Its rewritten commit is `b4b5a6e178f1d22f815ab3acc7253719adafcc78`; the rewritten `archive` tree there is `2ef18e02125cae4f4896afabc0e5446092cc45c4`, whereas `"protected_archive_tree"` records pre-rewrite tree `d2ae9f5c2c432ad144f681fc004e55dd4cc0a7c5`. `archive_sha256` (`5a4c98c2…`) refers to the external archive bundle, not a Git tree. The tracked `reports/Moltar Evidence.zip` still matches the recorded `sdk.sha256` (`9f2e50db…`) byte for byte, and both tracked evidence ZIPs pass CRC and all internal `SHA256SUMS` checks (25/25 and 130/130 entries).
   - `research/colbert/experiment/REDTEAM.md` mentions `eb11543` and is itself SHA-256 pinned inside `reports/Moltar Evidence verification.json` (and inside the verification ZIP), so it is left unchanged.
3. **Immutable archive and local build-directory names keep their embedded short prefixes:**
   - Archive filenames `moltar-evidence-eb11543.zip` and `moltar-determinism-eb11543.zip`, and the ZIP member path `moltar-determinism/moltar-evidence-eb11543.zip`, are referenced by name and pinned by SHA-256 in `journal/moltar_replay.py`, `Value_probe.py`, and `verify_market.py`. Renaming them would break those pinned checks.
   - Local (untracked) recording directories `build/cog-to-cogs/end-to-end-01a512b/` and `build/cog-to-cogs/state-redteam-c4202c2/` are hard-coded by path in the hash-pinned `engineering.py`, `application.py`, and `local.sha256`.
4. **Freely editable docs and scripts were updated:** root and archive README/architecture/changelog/performance docs, `journal/moltar_raw.md`, non-pinned `research/cog-to-cogs` `REPRODUCE.md`/`RESULTS.md`/`PROTOCOL.md`/`README.md` files, `historical.mk`, `research/colbert/experiment/README.md`, and non-pinned market review Markdown notes now use rewritten commit IDs. Every `git archive <commit>` instruction and GitHub commit/tree URL pointing into this repository's history resolves in the rewritten object graph. Two dead local `file://` links into a temporary macOS directory and two `/home/<user>` paths in unpinned files were also cleaned up.

## Complete commit map

Each line below is `<pre-rewrite SHA-1> <rewritten SHA-1>` for all 164 commits. The 6 unchanged root-ancestor commits map to themselves. New commits created after the rewrite (such as the commit adding this file) have no pre-rewrite counterpart and are intentionally absent.

```text
1b51027d6f8ee64acaa460c68a22f18ae2ac1ba4 1b51027d6f8ee64acaa460c68a22f18ae2ac1ba4
8f22e62c12cc47191f5efc522586d24c0b7a57c7 8f22e62c12cc47191f5efc522586d24c0b7a57c7
849e571c917cd72129541f8047f06ed60d7279f4 849e571c917cd72129541f8047f06ed60d7279f4
2c32c5f255fe9ddc81e4f2f07eea281b9c367886 2c32c5f255fe9ddc81e4f2f07eea281b9c367886
d30eddbf6ea5521388551607be64881f3b215cf5 d30eddbf6ea5521388551607be64881f3b215cf5
c152afae8f5e4a7899dbd6d0e5266ce77a474cf2 c152afae8f5e4a7899dbd6d0e5266ce77a474cf2
4d92ed6d6088c4821f5ac4c62fa916b9a6fed452 bee7662b4bbde693b5ec5f6c7b9d735b5e5b1034
8ae959d1f9f00315b14c79c0e46ffb9459dbf532 1a20d26c3ee1ced0aaaad8900175dea56b67fae0
b74144cbec897f3670b23377f856191ce3429afa a87d6ff2e79fe35b1d88c403c7aa24a055ff90b7
f0d1acc7ccf2d1046f8563f3c1cac3a51c3a1080 a20f63680c6d2d1a6486c4ef427b4b62ed0599dd
eff9028ce367910b220dbcb6998ba8653d67b454 bebce1f1392cefc56be61be6ba59149b71ee9263
b0aedd990ddbea75901bb1c39482555cf88d66f5 15432cabc1189bda24553c5ed41b528ed68a957d
b2e4a181a828fa0e49548bd4b954706327088f5b f487027874a68bfabedb795fcac39bc2e026c6c9
678bf8a663174a554d35b5ef8cb092f84b7dd878 155701de0194ecb93ce675696ed02626de8a0811
e78dd659084dfad4504a607574f5da049ee208bf f4c764aef465f82cc1d26832df069dce5a1ac941
53e8bc29c923597599f658a5c4165edd576582f1 01b09900293976d2b1ee9e166bf49aed8acfe697
7800ab229acb8b99f45c240ecdb00cbeaa22f58b ec378535c38191a5bd39beb463f126fd34a183cd
d5516e02871b86ab805983acd495d7981a713650 846d7c9ac8b1420144345eff5315056ba178f9c7
e614680545f55a7a382c5535912ac78c6f007007 38ac7b11f3338bebb478409330c2f5c449b633dc
9c0a38b8dcea1fe6296294c6c25b00b74c1c86e9 1de3670d9797569498147120e46d88390a5cbf0b
2e02427a2520f1a6e02771108ec7773f40fcd057 4703d891d9f402e7a4752a7d86f16c10149c0f88
e138fe8ceef95e53a573744c951279fdbc9ac8bc 4bffe3dbe8195b5f4aa096b4f79c74d54dbca624
3ad79ad8808db008fa85bdd726d88375a29b6035 0dca2cc879a7006500bbec76f5376e8b263eb968
fe86bc4f69a74a2f42ce8ace75a58b385943a1a7 0ec65dec1f3e725de23385fc3e98e1fbc4e17dc9
51f83e53562b637532d98f1a7540f660107af740 0d0952ab52af6841737100e078c9eac3a2f7109c
8524d95aae5e6e03dff8081e84ae08321318a5da 65e5a39bd21593312a274300b4b2daec805191a9
65918e67f990abea965c328214b81b9aac853a0b 80ce25bb126e2ecd618d547823cfdf48890f0b7a
f9c4422883bd84978f5972ceb680e95d357b101a 211700f3fc16b8c147994661b37b034916ff8ec0
8f676fc42caa09a0630c320e4dc5665fe210295c b7400c9d0446a1f6d074716b9a80dee4d7c87e7d
aa5391ae7e00a9ee56a0245a7b8461868df13927 cbec817b016dd63b15addfab69728aa2da3a694f
cd734100f52a0593728165780b005e8cbd0f7f80 639f074443ffd869c5584670f1a39f2838ea8afc
473014bbeafce48d8d2b286d8aba5bb98588bfb0 2e6d6978240fd2765827d2c38d78e2582d0c6c98
d8e7c5f1f52c2e02fc14fe8d3ea83c81ca207f92 4a9cc9495d7086c6b684bdcfc301c0b7fb9c6c7a
1385cb40dc3502ae98d502ac3cb0a78d4924461c f32bc669d9b9ef43ba94d1144875c5a5cf84184f
94849af016b6c3856846269d88b169486ea22167 e616520bca3554ff7c1c907e0170eb891f42be7e
edd51011765fc83bfb9fad952f30c279c998c675 b9e88b224fb1c51bdab75fc2fac3c4922c0eeb60
01a6ffaa2ba21174ae0d0d743b35e46be07bfe37 d06d8199ccb02c66c485847be3b507537f989501
0a7aab76ec833607223c6a67b7221ea5f6abf035 4045b1ca3381e1634efed62ce28943192c35bdf7
09ddcb32b97b1f1dd1e96219147c302aafa5c079 c48401c8b27ce0f9ea176c0443f59c821bfbaeb7
ec814077c1884747c6e18ce1dbaea4783e361051 213a053767a34ed19aa0f8579ab6246aa5a5e0c1
a8ffac22c1cb12956440979bb628fe737a6d5049 d572bcbcd5f5b50d82b1ea97bdfda5d99bd26d95
105bf26970894638330d84239251c39ea4891a10 2119bd9900f39f1565ad1001a1f716a87fc16a99
73ec9cd1db8a594f86eddcc7c73978d9ab973578 34f7c82ea897834712f977f7c8d8f9ae05ff8dc4
8684ec8bf38aeb42ab1dddf72bd83f5b72f26154 7c468475e0d61ff8c6ea6bbe2c26d382c08de38e
bb06404de20f2a8bad28cb42b99f0b7acc416602 12ecd1305fce448cf0b06739dc3e8b1202b452c1
5bb25df3105a1c23d20a516b640537cf209abef4 e9352fabc8ba81dbc9d67d46feccf13159abfcfc
77d298c48602f1d075d1417d3bed3be9ee438b47 629a0efbeda4e08caf71a4d1dd8af069f1cf3520
230fd833bf57ada86d987695d984952d996cfd62 6be9362ee53f53468a1e812f26494c4af1ada1e1
8285cd507a5289a0367643c215798435b5584b54 5fe991efa710cb6f2caebeea1cfaecfdd85d0543
bd48b0294c7d4184425934ee07f48af13a3aa2ab 05c82f5ae1cbbabd8a21904320b09f0a464a7014
833459e776760f9325f9469bd7ff7c05c910155e 8920b8287eef8babda0f388138d257dab6cc1619
2e4865613b16675384a13f811dc5c82a3dd0780a 98695196022e24d78181d31aa63b81683fe0277b
fdef935c38f6f761c176eaaa3932549d78e7f8b4 56b33abe1acc085d2f7b3b5ccbbfce063f9fa10e
15322c5b2217238f931150ecd5f70233c8a874da 172bf1d8e57576fcec6517e94c3a3a5c9ad86fb0
f0066644d468433c56bcf1b9ce01bf8459ebd99c 5f9a2e16623b7139ddd5beaaabf4eec11d7737c2
70f3c61c096e6d298c178fdf893fe747d2f8e7f6 3e25a963f362938241a972eb0cb46ac58146706f
e9c7e02922a7e3044bc9162347fe3c9f0d94f2a8 e7ab444c5a25f70a8752feb6decdfa1d2a361ae6
9898001f08fa7c1fea8a639ef5ccc40c3593960f dfb0f058c59974e76c1f7320732d6c1c6e0862a5
e40726fceb557e8d00697e5f5f5948cdc8c6f8f0 b8497134adbf44f3769e855fa644d8eb4c4880af
f21ed3d5e15678fb7e219e21f2a7c9e0e67835e8 e3d624e1acb532bd421de08bdd97783f70c7596a
982a42f7c53b82ea4bc0fd1ad8c4751e8b3f5dfa 75b2c7a4c1823d01cf832a2480b0df4ae8c6c21a
1d16ac348f288cc287d9b35ac56c10934b0a774f 313b41bc26fbfb2615254104d7ecb31514755670
92e4b2c803847229dde2f76f2aa1e16c7059a0f3 e6fd5e76a265e82a5fd19df931ee05508c390b14
5bde50116d9d4c327993041e6797c1fedf9255b1 38d6c54d9e9a9b55ae16810a87a4f3b01f9b145a
4da48059713f0884141950ba18eb1e14ec8b863d 471b694c3206ed1ca193846e4a4131859a098970
da618d0fc331003b2855c85855042a9649dd0bc2 e82b2582fab277830e70770a5060c8bdac620c7c
15d157b8c9ca3f2d7d803ab0196d5f45534dcc97 337352efc72bf10a3cd920f61e0bb21d0e607c4b
13cc1a244cf079329cae4bf8410efbf71c43d4bd c00a783c7c529fc1f3477976bec9ff2215f1f6d6
8283dbad700ba42cafbedff9c048ac64fd72f994 d4bc17c2b56ff931e777ab2e0c13956cefd05d90
f08342c1ab20b5a67d6085b954bd65fcc26721a6 2de030c9ad1c95c247c8ae3238011ecf8e042846
901faa3992fa303f5584d36f5901319ab9823127 20e875076877202011884ad8f4351e062396ffc2
ed6d08920c2b64438ff243853ef6672aa30764e5 77a127cc2bfccd7a8c0219a527619d5006b49505
8a2402068e75c47689a2aedf475bceb37e071769 3a7efb39972ac8264b08ff07dc268f5e6db1bcaa
6941678b5a48a28867838c544b1d7360bf796ea0 c1b29e29f22aec47cdd9d192c19397e7c6d3014b
720a81b27083779415dd1a7d1f42cc75f67dd4ac 2d4d20167a9439b36f122f5d36b56894dfc53161
69c0a5bbb153c4081e1cb54ed481e8008c158920 7993f7ddc28992695f6019a29cb76b631f4ab45a
061420397ec9b0b5a4b3810af6f3992d98917838 3571b6a8fd88ab7b47e2741416b5bfef0f23a69b
bd3dad3f9df00989e46ee517d663bdbb7f55b2ad 84200a82b09e2a04aa2045787ca96d38ab006055
89b555e9c7345215b260776376a338118fb8665d 862447c646b0151b3bc19e5159e1d9df3b5eafab
0db4425a450d37cb11f1e75e016ac021af7e1009 03605b7ec71e010955b4f9df052c627b9c1203a9
75829b8c62534b43ab7d876427bddfef43ab2ca0 012603a14b08cb3b237ce517f1a87f4df99fbbb1
3184ced079e96cf946264c4509ab95dd5ee574fe 05452187647b2aebf105c3a740bd9a591e73ee27
befeaa558bf73cd20e0b12e1f1f2533620e15732 c82df210842e0d0f7362f9080ad5c40f265403f9
dea7fb2495f4d755514ba6b716d66b6014ac29be 48ab0701f156e2da4efba30cc1b6482a22b88b76
18ad8fc60c58b5555d9d596662c89de9b2c1bdb8 4d6a67f88c89a072bc6437e51e2948d9cc2fd726
3679079625f3686c83570d58ba2aa1bba20f398b 2f34696a8cad5eb0209cdd91290f19d6c767bd3f
15e56bbc5ee4f86862eed3b565ebcedfcce36c13 8d464532e19ea27c3f7656abbdb78ed09c7cb618
2515024bc473a38c1fdaf4a838f4c76bf46bbd75 0acee4f32bbeb382d399448b63f0e9c99e639cba
ffaa1407a6f8acebc0f7971e875ce05d0006e3c6 e895ab48350a87692b85cb526df394f9a2e3a35e
9ce1233eb6a73c5658312dacc668a75cc83e5a67 4d57b28f493f81c024a314da1bed74203e122592
7c200a114882d7ba400681be653bc97681dafb6e 8024020f28730ec0cb111442a5cc65073f67c570
64f773444377f52f9969ef9f2bf6e6b2cfda8425 da73bc0267b6f73941070a2e5351f21da46d55ee
b0f63d58d0c1373b2e56a449d7f44496b6c3fc2f e5e4895f0c3d4a81c235e76d5ee4c66d2e5228ec
5848d7d0d61fde8ad05923a26457a1cc5fe8f966 cdd440c93108c51a344cc76b3e1f7cadd632468a
4b978a726acc5b727ab77ba7e347b6fcf32f18e0 142a8e8243b24be5e9e113621e1991e0dbc72dc7
763ee59b9b59635d1f40a1b4ec1a7701fbd4c850 1f64590620a7b0a3c1b7ece6eedcbf82fe1e3042
e65a47d95af3f4713b165a440144ebc607b04116 94e9c8957b21f317aea671e0831930424dc14413
af767fd1dc5dc7463edf742f616a4d861e6224b2 3a595de3a1fb8992953c3a2be5db1357064feee4
224a215b48f55c786078342434954d5646ba6f00 06b1a6b43ad5c61df53a337ced63038b3c459a54
b35b22c07a58e2aeefd83bfdf7b39926d319771e ca1ccf896d5696c317e07a9f9f10b6d9a20be00a
26237880f2d6a6dbf0093a91c42f60bb89c6086f a427fdaba98cdb8e7001c12ff13e1ba204a0a9f0
7445fc1a37126eae47b7a2f297d5a2fd56557482 020c2bcd1e378fd59802d3fa3e1b16a1ae057563
65810c441cd46341209c76a595ed5a57ea7c161b e5bc3816e532456a63a327c7c2476a432372a846
5f31b55013a508ff9c9eb7341d5b1d415b733e46 348bb40b31e07fd02c5e423667b0e91a029422fb
d7a63207a00039acf0e2cceff757e0872a3a4127 607a03510ab29da53522b027eb8ec1e813fca456
7cda8d5fdedd2ab1dc6b2bf8052f4e9acfb59bd3 f7e670ddb458472fe0bd1e3b5d2385398b519fd8
d4e9577ad483d7b348e3fe074101aa79429205db 6ac3ba2686be4f6f6ccc2cf2296896386fe41583
44ac2ab4a40076008db028ebf4c05d4bec8a5445 c54bf308f36281dfc540835d8f55b0cd886042f1
d5203539f7c62a9bbe2639a81d9362048f5b6c27 01aa811e4e24bbece7333fefc2ef318f853eb164
a31da6c13a7d675e938b12406b0d7ccf1432f7f5 987269eab657f76bd375b7f045a527b5b968bb5b
b14ea3a469fd2f738f6c60e7862dfff533cb0d52 ac4e2230c56f8fa9b3435d698ec641cdffb0ffc8
6c38e3897b1799537b0a9014afdec1d70c10efe4 330fc8b6b31ede7f6a688b41d3f12ee2f06e1dc3
d768b4b230edd54f98349541a2ddd5c556e6961f cb41f6adbb86b85a56aa329ca1de5bc0b3db66e2
98092f39a35a31b38879ebe97c4ddd1ff704873c 215d916461421adf391ca85cdfe741f3916d3521
43cb9a4771a6b4eea2341d3c17b104858d15dbde 91733b859602059a7dbc7253249fd77528a89ad1
ac086bdffb07e1816bec784de9005d9bb9def0b3 1b8eca5257be7ecba89bde2fe62b1cf1a2d7ef84
8cf3e61a919dd11609b8e89eb06735dc88400cdf 1aa43acae87eba6f611e6c3326155b2bb7a1246f
5e540c73a3f1fd3240cc40e845f635ae753330bc bbd73b39ba660b5a176abff3c505590710356aac
6547d411f8e96de9f312d73252355fbf5a8f106d d21b28aa7737431caaaa6111f705057267a0a0f4
82ac54f681a8f67c568745fba91aea9ad5f51222 bb11db8b892bf9c06de5e4f3a4bb26693e05ba0b
f326a73981f17bf95169eafea463d345f6969221 c97f6715cb5c7e931a647c0f3aa88771b6646648
14bc830fbc147523dded4309f3da01497dadfeed aa962ef0179aa8f8357ccdea7572db62d3ec1864
083f8a1b18de82a48c8563fc140746230d84c684 006bb84838e46376eea7c3c09de7db7aeb8fa7df
fccb404d0663b3513da08eedfcc07197a43ff372 9f505c427c6760fc0311a677485b1d440dc5af78
bc010d875fb8cf45356a54d3e58c0d83fa3bce34 4b8d2d3a5e0547c71661e2d424b8c89036fbab1f
9402873fb6a9d0b5cac0c14fbd9ac086364662c0 0c90ae6c14e4cc84a940dff56abdfefa2344af4f
444768a651a8151e7b807770ae5f46408ac49e5c 6ca89c2d7b63d0986bbb11654847125c4d78ba3c
6c3a5836bb16825c84f2bbf499bf0fd00f7f3aa5 5d9c3a56fff99d28313521d6fd51ef037ff7171c
5555992e99848bc7c1ce9757e8a2f14d511ee66e 231081ef6a31cfd0266a72d6f9909928a4e9c54e
df32ecac89ecb0a708563b8a15cbed223626b46b 7ef50d293c374d8cf4ac374127e34dac5391362c
1aec399ea7ac83e155ff7a976fb57caf0716939b 7fb796384c6ad7de5fd8ed6f21acd309a2ef0fcf
090bebbf3a407e14bad2e50ebe7cebebf98599da f7f59d8b992f50d7b5ccd609ea6f53b17abb00db
449a0e8e0e1f00fc713fa5b00e9052dc861a3245 6854ef675c0bbcbea94259f85801d586bc084e25
cc30e69016027a9bafcb2e1233fc6d954c2ddbf6 ea753fb45f78d7ab3f70cbafa73299376e88099f
eb11543f2c1ea265bd39bb96c89fc51f87faa5c8 b4b5a6e178f1d22f815ab3acc7253719adafcc78
5867a15affd6bf5049675412ce19b51108a7880c a8b8009312aba7d6b08352123cd53a48e495fb60
5613562698a7171ab50c7bcbdf697ccc9ff3402c de9820f415a69ba408d51746a2d5b6ed98c5fef9
4cf4fbdbc6e4deb3acfa93b974191ab5a10e2489 5825cfa9a230e1b8dc50be0ad91b212c97157f6a
de9669b3789053ee4640c2fa237db119d990da7c 2ef2a4702cc6eae94086a7cb998949281ab20805
423240ffed52bef062b9e8e1281f72b30d15e35d 828538d669721d6397a3e6ced22eb4355010d2d2
d92f57f8995d8a21e0318cc8ba2ed17a4ff4408f 9c641177c669e2f55d4047028c8cfe3e1f84d0f1
990d9723819106fffd63dc90da1aa972c6e0b17c 58ff4ee09684cf487049abfe9b268a8e9b1f99a1
0beb970df994728c75e949d36ada832f79e17fd0 6b8efcba9f283676662f27eb6e94be02e15747b3
d654666ff81c052df25dbd05d1e992196c0c488f 354ab0c2e4128dee75ece3dea87ffa6c6993e235
01a512bbec566333a4f9f98f02c9fc3d6233c74d f37871001975b53391355d92bbb3108a185552a0
88756e74a2143ec5240a5c52c3bb73daf27bb62e dda277c498c95e2bdb5bb2d95d44b690b351a4ce
c4202c2746e1211e26c287e78c2626c933683e3a c10d500fbc6a15a27bb63e6e317b872be60cde49
bca714ef6f432d2137551dda56e38f09eb35cddf 512ba548ed7712b628d96e821124e55112311547
4bae98ea1ffdc87f8522670d15599255d3c83253 3d3ddddfe9c26a826ea2dd901d48b45c287a97b1
9021acf8c950e2078a725242c9901c808b542428 dfa5722599094bc8849a7870e0d0beb25a459d88
fb2aea660de8ccc89bf6dc3ef24634f1a9c2ead1 2bdeafe3601aef472bf3bdc040de3c4090f0583d
9a00078f03aa6fbc80cfab1e07c2ca55bc7c5c49 5fdb97c9711fbee1b56067e60791954ad2aeb55d
6b6119f457a9d6384b901ecb12a2a3bb7a27872f 60e8df3b0af4885317f27b088e67a7f2f262945b
07215150e4699f1cc927422458bfb6c9ab706021 9e2762b5489a337e7de83115b61d1371bfd4596e
3aed379c0aff1779710cb7b9167858b3544b5f84 1d1c105f4f7ab3b518f877c38257d6a59dbd0f69
5828756ca2b84df8e178bef04d84580405f014c7 3262a188fae9cdd879106a8b48ccefc952df26ac
bb3a7a432ebcb392123341aecfd6ddee10abc432 424e47de0b0e3284ce247e6f12d5ff7078e8ff17
b39cc7ed956b4d6a790cf960b961823c0a6ec62b 6ddbcc24b1fc0a7293cddb54075f664a45b0cfd5
d7771abcf5bc6a26f41b8ac3ba1bd19c51d41627 9bf3df2a97cdcb9ac9b2e8d1446f6e65ba863eb9
dd19c79b883d853cd1c69e954cac47a35f789071 07fe019ca37f50358b4a7b78f9f6acd0296eba1a
eb9c76a041c15b9253b5f20f6e18c35146e43db4 919b71c7652edfbcb48a7dba5862778dd83eee59
648fdba23e939b5ebb65d8a180b87711ef52de5a 73f9d23a160a3d108b5f4f952375acd82a66991d
f1f52f33b683fcb7b72e7714c3740aa7bf98322c 8918fc19c66f3ee47db9c257c0e3bd339f2c31c9
8978374ee66e6aefbb31bbb8e5787948dd948301 a7f1e1f0b1992c084b8b0f498affd43bf2819753
```

To translate a pre-rewrite commit prefix (7–40 hex characters) from Python:

```python
import re
from pathlib import Path

def resolve_old(prefix):
    text = Path('HISTORY_REWRITE.md').read_text()
    pairs = dict(m.groups() for m in re.finditer(r'(?m)^([0-9a-f]{40}) ([0-9a-f]{40})$', text))
    hits = [new for old, new in pairs.items() if old.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]
```
