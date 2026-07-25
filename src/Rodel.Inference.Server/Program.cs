using System.CommandLine;

namespace Rodel.Inference.Server;

/// <summary>Entry point for the combined daemon and CLI executable.</summary>
internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        var root = new RootCommand("Rodel.Inference — local model inference service and CLI.");

        var serve = new Command("serve", "Run the inference control plane in the foreground.");
        serve.SetAction(_ =>
        {
            Console.WriteLine("serve: not implemented yet.");
            return 0;
        });

        root.Subcommands.Add(serve);

        return await root.Parse(args).InvokeAsync().ConfigureAwait(false);
    }
}
