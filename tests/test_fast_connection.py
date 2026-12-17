import socket
import threading
import unittest

from synbit.client import ServerClient, ServerError

BODY = (1).to_bytes(4, "little") + (2).to_bytes(4, "little")


def serve(replies):
    """A one-shot server answering each connection's requests with the given raw replies."""
    listener = socket.create_server(("127.0.0.1", 0))

    def run():
        conn, _ = listener.accept()
        with conn, listener:
            for reply in replies:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += conn.recv(65536)
                conn.sendall(reply)

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}"


class FastConnectionShapes(unittest.TestCase):
    def ask(self, reply):
        with ServerClient(serve([reply])) as client:
            return client._request("GET", "/x")

    def test_content_length(self):
        self.assertEqual(self.ask(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n" + BODY), BODY)

    def test_chunked_in_pieces(self):
        reply = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\n" + BODY[:3] + b"\r\n5\r\n" + BODY[3:] + b"\r\n0\r\n\r\n"
        self.assertEqual(self.ask(reply), BODY)

    def test_body_until_close(self):
        self.assertEqual(self.ask(b"HTTP/1.0 200 OK\r\n\r\n" + BODY), BODY)

    def test_error_status_carries_message(self):
        with self.assertRaises(ServerError) as caught:
            self.ask(b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\n\r\nfull")
        self.assertEqual(caught.exception.status, 503)

    def test_two_replies_on_one_connection(self):
        reply = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n" + BODY
        with ServerClient(serve([reply, reply])) as client:
            self.assertEqual(client._request("GET", "/x"), BODY)
            self.assertEqual(client._request("GET", "/x"), BODY)


if __name__ == "__main__":
    unittest.main()
