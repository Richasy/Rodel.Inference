using System.Net;
using System.Net.Sockets;

namespace Rodel.Inference;

internal static class LoopbackPort
{
    internal static int Reserve()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }
}
