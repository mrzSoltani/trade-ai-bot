import { WebSocketGateway, WebSocketServer } from '@nestjs/websockets';
import type { Server } from 'socket.io';
@WebSocketGateway({ namespace: '/dashboard', cors: { origin: '*' } })
export class DashboardGateway {
  @WebSocketServer() server!: Server;
  publish(event: string, payload: unknown): void { this.server.emit(event, payload); }
}

