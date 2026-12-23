// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Raised when a model could not be produced for a request, or failed while serving one.
/// </summary>
/// <remarks>
/// One type rather than two. A caller cannot act differently on "the worker never started" and "the
/// worker stopped part-way", and both carry the same <see cref="Error"/>, which says precisely what
/// happened. A second exception distinguished by nothing anyone branches on is a second thing to
/// document and catch.
/// </remarks>
/// <remarks>Initializes a new instance of the <see cref="ModelLoadException"/> class.</remarks>
/// <param name="error">The classified failure.</param>
/// <param name="innerException">The failure that caused it, when there was one.</param>
/// <remarks>
/// Two overloads rather than one with a defaulted argument. An optional parameter on a type
/// that also carries wider overloads is <c>RS0027</c>: the default is baked into every caller's
/// compiled code, so adding a parameter later silently gives already-compiled callers a
/// different overload from recompiled ones. The BCL's exception constructors avoid optional
/// parameters for the same reason.
/// </remarks>
public sealed class ModelLoadException(InferenceError error, Exception? innerException) : InvalidOperationException(error?.Message, innerException)
{
    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="error">The classified failure.</param>
    public ModelLoadException(InferenceError error)
        : this(error, null)
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    public ModelLoadException()
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, "The model could not be loaded."))
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="message">The failure description.</param>
    public ModelLoadException(string message)
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, message))
    {
    }

    /// <summary>Initializes a new instance of the <see cref="ModelLoadException"/> class.</summary>
    /// <param name="message">The failure description.</param>
    /// <param name="innerException">The failure that caused it.</param>
    public ModelLoadException(string message, Exception innerException)
        : this(new InferenceError(InferenceErrorKind.ModelLoadFailed, message), innerException)
    {
    }

    /// <summary>The classified failure, so a protocol adapter can map it to a status code.</summary>
    public InferenceError Error { get; } = error ?? throw new ArgumentNullException(nameof(error));
}
