// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ModelStoreLayoutTests
{
    [TestMethod]
    public void GetBlobPath_ReplacesTheColonSeparator()
    {
        var layout = new ModelStoreLayout(Path.Combine(Path.GetTempPath(), "rodel-inference-tests"));
        var digest = "sha256:" + new string('a', 64);

        var path = layout.GetBlobPath(digest);

        Assert.AreEqual("sha256-" + new string('a', 64), Path.GetFileName(path));
        Assert.AreEqual(layout.BlobsPath, Path.GetDirectoryName(path));
    }

    [TestMethod]
    public void GetBlobPath_RejectsATraversalAttempt()
    {
        var layout = new ModelStoreLayout(Path.Combine(Path.GetTempPath(), "rodel-inference-tests"));

        // A digest is interpolated straight into a path, so anything that is not exactly
        // sha256 plus 64 hex characters must be refused before it reaches the filesystem.
        Assert.Throws<ArgumentException>(() => layout.GetBlobPath("sha256:../../etc/passwd"));
    }

    [TestMethod]
    [DataRow("sha256:" + "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", true)]
    [DataRow("sha256-" + "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef", true)]
    [DataRow("sha256:tooshort", false)]
    [DataRow("md5:0123456789abcdef0123456789abcdef", false)]
    [DataRow("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", false)]
    [DataRow("sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg", false)]
    public void TryNormalizeDigest_AcceptsOnlyWellFormedSha256(string digest, bool expected)
    {
        var actual = ModelStoreLayout.TryNormalizeDigest(digest, out var normalized);

        Assert.AreEqual(expected, actual);
        if (expected)
        {
            Assert.IsTrue(normalized.StartsWith("sha256-", StringComparison.Ordinal));
        }
    }
}
