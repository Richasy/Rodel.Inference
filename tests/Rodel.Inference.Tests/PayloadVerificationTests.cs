// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;

namespace Rodel.Inference.Tests;

/// <summary>
/// Whether a downloaded backend payload is what upstream published.
/// </summary>
/// <remarks>
/// The archive verified here contains the native executable this daemon runs, so the whole outcome
/// space is asserted rather than the happy path: the difference between a truncated transfer and a
/// rewritten one decides which remedy the user is given, and getting that backwards is ollama
/// <see href="https://github.com/ollama/ollama/issues/941">#941</see>.
/// </remarks>
[TestClass]
public sealed class PayloadVerificationTests
{
    private const string Good = "sha256:52133a0a5a8f6035b1bdd2f89c3425ea8b742413d9bdb9a2dee30e3a1681b18c";
    private const string Other = "sha256:eb661eb8709398e3d825663d261847dea73708c09db540bb5fa267cb04224a91";

    [TestMethod]
    public void Check_AcceptsBytesThatMatchWhatTheReleaseDeclared()
    {
        var check = PayloadVerification.Check(Good, 1000, Good, 1000);

        Assert.IsTrue(check.Verified);
        Assert.AreEqual(PayloadIntegrity.Verified, check.Outcome);
        Assert.IsTrue(check.Explanation.Contains(Good, StringComparison.Ordinal));
    }

    [TestMethod]
    public void Check_RefusesWhenTheReleasePublishedNoDigest()
    {
        // The model store already refuses a blob a registry will not describe. A backend payload is
        // the stronger case: it is executed rather than read.
        foreach (var missing in new string?[] { null, string.Empty, "   " })
        {
            var check = PayloadVerification.Check(missing, 1000, Good, 1000);

            Assert.IsFalse(check.Verified);
            Assert.AreEqual(PayloadIntegrity.NoDigest, check.Outcome);
        }
    }

    [TestMethod]
    public void Check_RefusesADigestThatIsNotTheOneAlgorithmThisProjectActsOn()
    {
        // Attacker-influenced: it arrives from a remote API and decides whether native code runs.
        foreach (var malformed in new[]
        {
            "md5:5d41402abc4b2a76b9719d911017c592",
            "sha512:" + new string('a', 128),
            "sha256:" + new string('a', 63),
            "sha256:" + new string('a', 65),
            "sha256:" + new string('z', 64),
            "sha256-" + new string('a', 64),
            new string('a', 64),
        })
        {
            var check = PayloadVerification.Check(malformed, 1000, Good, 1000);

            Assert.IsFalse(check.Verified);
            Assert.AreEqual(PayloadIntegrity.MalformedDigest, check.Outcome, malformed);
        }
    }

    [TestMethod]
    public void Check_BoundsAnUntrustedDigestBeforePuttingItInAMessage()
    {
        var check = PayloadVerification.Check(new string('x', 5000), 1000, Good, 1000);

        Assert.AreEqual(PayloadIntegrity.MalformedDigest, check.Outcome);
        Assert.IsTrue(check.Explanation.Length < 200, "a remote value must not set the message length.");
    }

    [TestMethod]
    public void Check_ReportsAShortTransferAsItselfRatherThanAsCorruption()
    {
        // The remedies are opposite. A dropped connection is fixed by trying again; content that
        // arrived complete and altered is not.
        var check = PayloadVerification.Check(Good, 1000, Other, 400);

        Assert.AreEqual(PayloadIntegrity.ShortTransfer, check.Outcome);
        Assert.IsTrue(check.Explanation.Contains("400", StringComparison.Ordinal));
        Assert.IsTrue(check.Explanation.Contains("1000", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Check_PrefersTheShortTransferFindingOverTheMismatchItAlsoCauses()
    {
        // A truncated download always fails the digest too, so the order decides which of the two
        // the user is told about — and only one of them names a cause they can act on.
        var check = PayloadVerification.Check(Good, 5000, Other, 1);

        Assert.AreEqual(PayloadIntegrity.ShortTransfer, check.Outcome);
    }

    [TestMethod]
    public void Check_ReportsAMismatchWhenTheLengthIsRightAndTheContentIsNot()
    {
        var check = PayloadVerification.Check(Good, 1000, Other, 1000);

        Assert.AreEqual(PayloadIntegrity.DigestMismatch, check.Outcome);
        Assert.IsTrue(check.Explanation.Contains(Good, StringComparison.Ordinal), "the expectation must be named.");
        Assert.IsTrue(check.Explanation.Contains(Other, StringComparison.Ordinal), "what arrived must be named.");
    }

    [TestMethod]
    public void Check_TreatsAnUnknownDeclaredSizeAsNothingToCompare()
    {
        // A release that declares no size still gets a digest check; it just cannot get the
        // more specific short-transfer finding.
        Assert.AreEqual(PayloadIntegrity.Verified, PayloadVerification.Check(Good, 0, Good, 42).Outcome);
        Assert.AreEqual(PayloadIntegrity.DigestMismatch, PayloadVerification.Check(Good, 0, Other, 42).Outcome);
    }

    [TestMethod]
    public void Check_AcceptsMoreBytesThanDeclaredOnlyWhenTheyStillHashCorrectly()
    {
        Assert.AreEqual(PayloadIntegrity.Verified, PayloadVerification.Check(Good, 1000, Good, 1200).Outcome);
        Assert.AreEqual(PayloadIntegrity.DigestMismatch, PayloadVerification.Check(Good, 1000, Other, 1200).Outcome);
    }

    [TestMethod]
    public void Check_ComparesDigestsWithoutCaringAboutHexCase()
    {
        var check = PayloadVerification.Check(Good.ToUpperInvariant(), 1000, Good, 1000);

        Assert.IsTrue(check.Verified);
    }

    [TestMethod]
    public void Check_ExplainsEveryOutcomeItCanReach()
    {
        var reached = new List<PayloadIntegrity>
        {
            PayloadVerification.Check(Good, 1000, Good, 1000).Outcome,
            PayloadVerification.Check(null, 1000, Good, 1000).Outcome,
            PayloadVerification.Check("nonsense", 1000, Good, 1000).Outcome,
            PayloadVerification.Check(Good, 1000, Other, 10).Outcome,
            PayloadVerification.Check(Good, 1000, Other, 1000).Outcome,
        };

        CollectionAssert.AreEquivalent(Enum.GetValues<PayloadIntegrity>(), reached, "every outcome must be reachable.");

        foreach (var outcome in reached)
        {
            Assert.IsTrue(Enum.IsDefined(outcome));
        }
    }

    [TestMethod]
    public void IsWellFormed_AcceptsOnlySha256AndSixtyFourHexCharacters()
    {
        Assert.IsTrue(PayloadVerification.IsWellFormed(Good));
        Assert.IsTrue(PayloadVerification.IsWellFormed(Good.ToUpperInvariant()));

        Assert.IsFalse(PayloadVerification.IsWellFormed(null));
        Assert.IsFalse(PayloadVerification.IsWellFormed(string.Empty));
        Assert.IsFalse(PayloadVerification.IsWellFormed("sha256:"));

        // The store's on-disk form uses a hyphen because a colon is not a legal path character.
        // That concession belongs to file names and must not widen what arrives from the network.
        Assert.IsFalse(PayloadVerification.IsWellFormed("sha256-" + new string('a', 64)));
    }

    [TestMethod]
    public void Normalize_MakesTwoSpellingsOfOneDigestCompareEqual()
    {
        Assert.AreEqual(
            PayloadVerification.Normalize(Good),
            PayloadVerification.Normalize(Good.ToUpperInvariant()));
    }
}
