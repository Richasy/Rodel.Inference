// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>Why a repository was refused admission to the recommendation pool.</summary>
public enum AdmissionRejection
{
    /// <summary>The repository was admitted.</summary>
    None,

    /// <summary>It publishes no GGUF model file.</summary>
    NoModelFile,

    /// <summary>It declares no base model, so it is an original rather than a quantization.</summary>
    NoBaseModel,

    /// <summary>Its relation to the base is something other than a quantization.</summary>
    NotAQuantization,

    /// <summary>
    /// Its base is derived from a model another publisher owns, so it is a variant rather than an
    /// original.
    /// </summary>
    BaseIsThirdParty,

    /// <summary>Its name adds more than quantization vocabulary to the base name.</summary>
    NameNotMinimalExtension,

    /// <summary>An entry in the exception table excludes it.</summary>
    Excluded,
}

/// <summary>The outcome of testing one repository for admission.</summary>
/// <param name="Repository">The repository tested.</param>
/// <param name="Rejection">Why it was refused, or <see cref="AdmissionRejection.None"/>.</param>
/// <param name="Detail">A human-readable explanation, suitable for showing to a user.</param>
public sealed record AdmissionResult(string Repository, AdmissionRejection Rejection, string Detail)
{
    /// <summary>Whether the repository may be recommended.</summary>
    public bool IsAdmitted => Rejection is AdmissionRejection.None;
}
