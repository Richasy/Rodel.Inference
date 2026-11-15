// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

// The tray is one executable's worth of internal types: a notification-area state machine, the
// policy that decides what it shows, and a run-at-logon registration. None of it is an API to
// compile against, but all three have to be asserted headlessly — the Shell command sequence in
// particular, because getting it wrong is invisible until Explorer restarts on a user's machine.
[assembly: InternalsVisibleTo("Rodel.Inference.Tests")]
