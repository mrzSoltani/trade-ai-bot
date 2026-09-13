import { Global, Module } from '@nestjs/common';
import { ConfigModule, ConfigService } from '@nestjs/config';
import { MongooseModule } from '@nestjs/mongoose';

@Global()
@Module({
  imports: [MongooseModule.forRootAsync({
    imports: [ConfigModule], inject: [ConfigService],
    useFactory: (config: ConfigService) => ({ uri: config.getOrThrow<string>('MONGO_URI'), dbName: config.getOrThrow<string>('MONGO_DB_NAME'), serverSelectionTimeoutMS: 5000 })
  })], exports: [MongooseModule]
})
export class DatabaseModule {}

