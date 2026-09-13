import { ArgumentsHost, Catch, ExceptionFilter, HttpException, HttpStatus } from '@nestjs/common';
type HttpResponse = { status(code: number): { json(payload: unknown): void } };

@Catch()
export class ApiExceptionFilter implements ExceptionFilter {
  catch(exception: unknown, host: ArgumentsHost): void {
    const response = host.switchToHttp().getResponse<HttpResponse>();
    const isHttp = exception instanceof HttpException;
    const status = isHttp ? exception.getStatus() : HttpStatus.INTERNAL_SERVER_ERROR;
    const raw = isHttp ? exception.getResponse() : 'Internal server error';
    const message = typeof raw === 'object' && raw !== null && 'message' in raw ? (raw as { message?: unknown }).message : undefined;
    const error = typeof raw === 'string' ? raw : Array.isArray(message) ? message.join(', ') : typeof message === 'string' ? message : 'Internal server error';
    if (!isHttp || status >= 500) {
      console.error(JSON.stringify({
        service: 'api',
        event: 'request_failed',
        status,
        error: exception instanceof Error ? exception.message : error,
        stack: exception instanceof Error ? exception.stack : undefined
      }));
    }
    response.status(status).json({ success: false, data: null, error, meta: null });
  }
}
